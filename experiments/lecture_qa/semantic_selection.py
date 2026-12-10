"""Verify and apply saved semantic evidence without importing model dependencies.

This standard-library-only boundary checks a v1 audit's exact saved bytes and
its binding to a verified parent bank. It does not re-encode text or claim that
similarity proves answer quality. Human and source exclusions remain the bank
revision's responsibility; historical review-only rows never become eligible.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import math
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any

from .common import canonical, fingerprint
from .data import _json, canonical_json, normalize_passage
from .review_findings import _bank_review_rows

VERSION = "lecture-qa-semantic-selection.v1"
AUDIT_VERSION = "lecture-qa-semantic-audit.v1"
AUDIT_OPERATION = "audit-qa-semantic-relevance"
E5_REPOSITORY = "intfloat/e5-base-v2"
E5_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
E5_IMPLEMENTATION = "wikivector.e5.v1:float32-eager-masked-mean-l2-no-tf32"
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_RECORDS = 1000000
MAX_WINDOWS = 4096
SCORE_FILES = (
    "queries.json",
    "query-bank.csv",
    "query-vectors.npy",
    "passages.jsonl",
    "qas.jsonl",
    "calibration.json",
    "review-evidence.json",
)
PUBLICATION_FILES = (*SCORE_FILES, "audit.json", "qa-scores.csv", "passage-scores.csv")
SPECIFICATION_FIELDS = (
    "version",
    "bank_identity",
    "inputs",
    "query_bank_sha256",
    "settings",
    "input_policy",
    "embedding_specification",
    "model_cache_manifest",
    "execution",
    "lexical_audit",
    "review_evidence_sha256",
    "score_artifact_hashes",
    "scoring",
)
# Exact persisted input contract of semantic-audit.v1. These literals avoid
# importing the Python 3.12/model stack on the A10's Python 3.10 revision runtime.
INPUT_POLICY = {
    "schema_version": 1,
    "implementation_version": "wikivector.input.v2",
    "metadata_policy": "unicode-token-prefix.v1",
    "query_prefix": "query: ",
    "passage_prefix": "passage: ",
    "include_title": False,
    "include_section_path": False,
    "title_label": "Title: ",
    "section_label": "Section: ",
    "section_separator": " > ",
    "separator": "\n",
    "metadata_max_tokens": 0,
    "max_tokens": 512,
    "truncation": "reject",
}
INPUT_SPEC = {
    "schema_version": 1,
    "implementation_version": "wikivector.input.v2:input-policy:v1:c5b2783325ea22bcdf2bd890ea077491b6ce22fadffa2b1732f66698f13df3cb",
    "query_prefix": "query: ",
    "passage_prefix": "passage: ",
    "include_title": False,
    "include_section_path": False,
    "separator": "\n",
    "max_tokens": 512,
    "truncation": "reject",
}
EMBEDDING_SPEC = {
    "schema_version": 1,
    "model_repository": E5_REPOSITORY,
    "model_revision": E5_REVISION,
    "tokenizer_repository": E5_REPOSITORY,
    "tokenizer_revision": E5_REVISION,
    "encoder_kind": "huggingface",
    "implementation_version": E5_IMPLEMENTATION,
    "dimension": 768,
    "pooling": "mean",
    "normalize": True,
    "compute_dtype": "float32",
    "vector_dtype": "float32",
    "metric": "cosine",
    "cosine_min": -1.0,
    "cosine_max": 1.0,
    "input": INPUT_SPEC,
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _object(data: bytes, name: str) -> dict:
    result = _json(data)
    if not isinstance(result, dict):
        raise ValueError(f"Semantic {name} must be a JSON object")
    return result


def _rows(data: bytes, name: str) -> list[dict]:
    result = [_json(line) for line in data.splitlines() if line.strip()]
    if len(result) > MAX_RECORDS or any(not isinstance(row, dict) for row in result):
        raise ValueError(f"Semantic {name} has invalid or excessive rows")
    return result


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _score(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not -1 <= value <= 1 or not math.isfinite(value):
        raise ValueError(f"Semantic {name} must be a finite number in [-1, 1]")
    return float(value)


def _score_vector(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 40:
        raise ValueError("Semantic score vector must contain forty independent query scores")
    return [_score(item, "query score") for item in value]


def _top(scores, queries):
    order = sorted(range(40), key=lambda index: (-scores[index], queries[index]["phrase_id"]))[:3]
    return [
        {
            "phrase_id": queries[index]["phrase_id"],
            "group_id": queries[index]["group_id"],
            "score": scores[index],
        }
        for index in order
    ]


def _numpy_vectors(data: bytes) -> None:
    """Check this audit's small non-pickle float32 matrix using only stdlib."""
    if not data.startswith(b"\x93NUMPY") or data[6:8] not in (b"\x01\x00", b"\x02\x00"):
        raise ValueError("Semantic query vectors require NPY format 1 or 2")
    width, format_string = (2, "<H") if data[6] == 1 else (4, "<I")
    length = struct.unpack(format_string, data[8 : 8 + width])[0]
    if not 1 <= length <= 4096:
        raise ValueError("Semantic query-vector header exceeds its bound")
    offset = 8 + width + length
    header = ast.literal_eval(data[8 + width : offset].decode("latin1"))
    if header != {"descr": "<f4", "fortran_order": False, "shape": (40, 768)}:
        raise ValueError("Semantic query vectors must be a C-order 40 by 768 float32 matrix")
    if len(data) != offset + 40 * 768 * 4:
        raise ValueError("Semantic query-vector byte length differs")
    values = struct.unpack("<" + "f" * (40 * 768), data[offset:])
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Semantic query vectors contain nonfinite values")
    for start in range(0, len(values), 768):
        norm = math.sqrt(math.fsum(value * value for value in values[start : start + 768]))
        if abs(norm - 1.0) > 1e-5:
            raise ValueError("Semantic query vectors are not L2 normalized")


def _contract(report, payloads):
    if (
        report["input_policy"] != INPUT_POLICY
        or report["embedding_specification"] != EMBEDDING_SPEC
    ):
        raise ValueError(
            "Semantic audit does not use the supported pinned E5/no-title input contract"
        )
    receipt = report["model_cache_manifest"]
    files = receipt.get("files", [])
    expected = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    }
    if (
        receipt.get("repository") != E5_REPOSITORY
        or receipt.get("revision") != E5_REVISION
        or not isinstance(files, list)
        or len(files) != 6
        or {item.get("path") for item in files} != expected
        or any(
            type(item.get("size_bytes")) is not int
            or item["size_bytes"] <= 0
            or not _sha(item.get("sha256"))
            for item in files
        )
    ):
        raise ValueError("Semantic model-cache receipt is incomplete or names a different model")
    execution = report["execution"]
    if any(
        execution.get(key) != value
        for key, value in {
            "backend": "torch-transformers",
            "implementation": E5_IMPLEMENTATION,
            "compute_dtype": "float32",
            "vector_dtype": "float32",
            "normalization": "l2-float32",
            "pooling": "attention-masked-mean-including-special-tokens",
            "truncation": "reject",
            "downloads_attempted": False,
        }.items()
    ):
        raise ValueError("Semantic execution report differs from the supported E5 implementation")
    reader = csv.DictReader(
        io.StringIO(payloads["query-bank.csv"].decode(), newline=""), strict=True
    )
    queries = list(reader)
    if (
        reader.fieldnames != ["phrase_id", "group_id", "text"]
        or len(queries) != 40
        or len({row["phrase_id"] for row in queries}) != 40
        or any(
            set(row) != set(reader.fieldnames)
            or any(not isinstance(value, str) or not value.strip() for value in row.values())
            for row in queries
        )
    ):
        raise ValueError("Semantic query bank must contain forty distinct complete query rows")
    rendered = _json(payloads["queries.json"])
    if not isinstance(rendered, list) or len(rendered) != 40:
        raise ValueError("Semantic rendered query count differs")
    for original, saved in zip(queries, rendered, strict=True):
        if (
            any(saved.get(key) != value for key, value in original.items())
            or saved.get("rendered_input") != "query: " + original["text"]
            or type(saved.get("token_count")) is not int
            or not 1 <= saved["token_count"] <= 512
            or not _sha(saved.get("input_ids_sha256"))
        ):
            raise ValueError("Semantic rendered query content, prefix, or token accounting differs")
    scoring = report["scoring"]
    if any(
        scoring.get(key) != value
        for key, value in {
            "query_count": 40,
            "title_in_embedding": False,
            "qa_template": "Question: {question}\\nAnswer: {answer}",
            "window_policy": "complete-disjoint-unicode-token-offsets.v1",
            "window_overlap_characters": 0,
            "truncation": "none; over-bound inputs fail",
            "aggregation": "maximum cosine per independent query over all windows",
            "query_score_order": [row["phrase_id"] for row in queries],
        }.items()
    ):
        raise ValueError("Semantic window, query-order, or aggregation policy is unsupported")
    _numpy_vectors(payloads["query-vectors.npy"])
    return queries


def _window_scores(row, text, queries):
    if (
        row.get("input_sha256") != _digest(text.encode())
        or type(row.get("input_characters")) is not int
        or row["input_characters"] != len(text)
        or row.get("coverage_complete") is not True
        or row.get("truncated") is not False
    ):
        raise ValueError("Semantic input hash or complete coverage differs")
    windows = row.get("windows")
    if not isinstance(windows, list) or not 1 <= len(windows) <= MAX_WINDOWS:
        raise ValueError("Semantic window list is missing or exceeds its bound")
    end, vectors = 0, []
    for index, window in enumerate(windows):
        start, stop = window.get("start_char"), window.get("end_char")
        if (
            type(window.get("index")) is not int
            or window["index"] != index
            or type(start) is not int
            or type(stop) is not int
            or start != end
            or not start < stop <= len(text)
        ):
            raise ValueError("Semantic windows overlap, skip content, or have invalid boundaries")
        content = text[start:stop]
        if (
            not content.strip()
            or window.get("content_sha256") != _digest(content.encode())
            or window.get("rendered_sha256") != _digest(("passage: " + content).encode())
        ):
            raise ValueError("Semantic window content or E5 passage prefix differs")
        token_count, special, content_count = (
            window.get(key) for key in ("token_count", "special_tokens", "content_tokens")
        )
        if (
            any(type(value) is not int for value in (token_count, special, content_count))
            or not 1 <= token_count <= 512
            or not 0 <= special <= token_count
            or not 0 <= content_count <= token_count
        ):
            raise ValueError("Semantic window token accounting exceeds the E5 capacity")
        scores = _score_vector(window.get("query_scores"))
        if window.get("top_matches") != _top(scores, queries):
            raise ValueError("Semantic window top matches differ from its scores")
        vectors.append(scores)
        end = stop
    if end != len(text):
        raise ValueError("Semantic windows do not cover the complete input")
    maximum = [max(vector[index] for vector in vectors) for index in range(40)]
    winners = [
        next(index for index, vector in enumerate(vectors) if vector[column] == maximum[column])
        for column in range(40)
    ]
    if (
        _score_vector(row.get("query_scores")) != maximum
        or row.get("best_window_by_query") != winners
        or any(type(value) is not int for value in row["best_window_by_query"])
        or row.get("top_matches") != _top(maximum, queries)
        or _score(row.get("max_score"), "maximum") != max(maximum)
    ):
        raise ValueError("Semantic aggregate scores differ from the saved per-window evidence")
    return max(maximum)


def _inputs(
    report, bank_manifest_data, corpus_data, corpus_manifest_data, train_dev_contents, rows
):
    bank = _object(bank_manifest_data, "parent bank manifest")
    corpus_manifest = _object(corpus_manifest_data, "corpus manifest")
    expected = {
        "bank_manifest_sha256": _digest(bank_manifest_data),
        "corpus_sha256": _digest(corpus_data),
        "corpus_manifest_sha256": _digest(corpus_manifest_data),
    }
    if set(train_dev_contents) != {"train", "dev"}:
        raise ValueError("Semantic selection requires exact train and dev file bytes")
    retained = {}
    for split in ("train", "dev"):
        expected[f"{split}_sha256"] = _digest(train_dev_contents[split])
        if bank.get("files", {}).get(split) != expected[f"{split}_sha256"]:
            raise ValueError("Semantic parent split file checksum differs")
        for row in _rows(train_dev_contents[split], split):
            if row.get("qa_split") != split or row["qa_id"] in retained:
                raise ValueError("Semantic parent has duplicate or inconsistent development QA")
            retained[row["qa_id"]] = row
    supplied = [row for row in rows if row.get("qa_split") in {"train", "dev"}]
    if len(supplied) != len(retained) or {row["qa_id"]: row for row in supplied} != retained:
        raise ValueError("Supplied parent development rows differ from the exact split files")
    reference = corpus_manifest.get("corpus", {})
    corpus_rows = _rows(corpus_data, "corpus")
    if (
        report.get("bank_identity") != bank.get("identity")
        or report.get("inputs") != expected
        or bank.get("corpus_sha256") != expected["corpus_sha256"]
        or corpus_manifest.get("operation") != "prepare-lecture-qa-corpus"
        or corpus_manifest.get("schema_version") != 1
        or reference.get("path") != "corpus.jsonl"
        or reference.get("sha256") != expected["corpus_sha256"]
        or reference.get("size_bytes") != len(corpus_data)
        or reference.get("rows") != len(corpus_rows)
        or corpus_manifest.get("corpus_id")
        != _digest(
            canonical_json(
                {key: value for key, value in corpus_manifest.items() if key != "corpus_id"}
            )
        )
    ):
        raise ValueError(
            "Semantic audit is not bound to this exact parent bank and prepared corpus"
        )
    passages, documents = {}, {}
    for row in corpus_rows:
        checked = normalize_passage(row)
        identifier, partition = row["passage_id"], row.get("source_partition")
        if (
            identifier in passages
            or partition not in {"train", "dev", "test"}
            or any(row.get(key) != value for key, value in checked.items())
            or documents.setdefault(row["document_id"], partition) != partition
        ):
            raise ValueError("Semantic corpus identities or article partitions are inconsistent")
        passages[identifier] = row
    eligible = {
        key: row for key, row in passages.items() if row["source_partition"] in {"train", "dev"}
    }
    for row in retained.values():
        ids = row.get("source_ids")
        if (
            not isinstance(ids, list)
            or len(ids) != 1
            or ids[0] not in eligible
            or row.get("source_partition") != eligible[ids[0]]["source_partition"]
            or row.get("document_id") != eligible[ids[0]]["document_id"]
        ):
            raise ValueError("Semantic parent QA is not tied to a development source")
    return bank, passages, eligible, retained


def _review_rows(payload, eligible, retained, inputs, packet_identity, import_identity):
    reviews = _json(payload)
    if not isinstance(reviews, list):
        raise ValueError("Semantic review evidence must be a list")
    historical, seen_packets, pairs, found = {}, set(), set(), False
    for record in reviews:
        packet, imported = record["packet"], record["imported"]
        if (
            packet.get("identity") in seen_packets
            or packet.get("identity")
            != fingerprint({key: value for key, value in packet.items() if key != "identity"})
            or imported.get("packet_identity") != packet["identity"]
            or imported.get("files", {}).get("assessment.json")
            != _digest(canonical(record["assessment"]))
            or any(
                packet.get("input_files", {}).get(key) != inputs[key]
                for key in ("corpus_sha256", "corpus_manifest_sha256")
            )
        ):
            raise ValueError("Semantic review evidence identity or corpus binding differs")
        sources, proposals = _bank_review_rows(packet)
        for identifier, source in sources.items():
            if identifier not in eligible or any(
                source.get(key) != value for key, value in eligible[identifier].items()
            ):
                raise ValueError("Semantic reviewed source differs or contains a test article")
        for identifier, proposal in proposals.items():
            row = proposal["raw"]
            if (
                identifier in retained
                and retained[identifier] != row
                or identifier in historical
                and historical[identifier] != row
            ):
                raise ValueError("Semantic historical QA differs from its verified development row")
            historical[identifier] = row
            pairs.add((packet["identity"], identifier))
        if packet["identity"] == packet_identity and imported.get("identity") == import_identity:
            if (
                packet.get("bank_identity") != record.get("bank_identity")
                or packet.get("input_files") is None
                or any(packet["input_files"].get(key) != value for key, value in inputs.items())
            ):
                raise ValueError("Current semantic review does not describe the exact parent bank")
            found = True
        seen_packets.add(packet["identity"])
    if (
        (packet_identity is None) != (import_identity is None)
        or packet_identity is not None
        and not found
    ):
        raise ValueError(
            "Semantic audit does not contain the current verified review packet and import"
        )
    return reviews, historical, pairs


def verify_semantic_selection(
    audit_dir: Path,
    *,
    bank_manifest_data: bytes,
    corpus_data: bytes,
    corpus_manifest_data: bytes,
    train_dev_contents: dict[str, bytes],
    rows: list[dict],
    threshold: float,
    policy: str = "both",
    snapshot=None,
    review_packet_identity: str | None = None,
    review_import_identity: str | None = None,
) -> dict[str, Any]:
    """Verify a saved audit and return inclusive cutoff eligibility for parent QA only."""
    cutoff = _score(threshold, "threshold")
    if policy not in {"both", "qa", "passage"}:
        raise ValueError("Semantic selection policy must be both, qa, or passage")
    directory = Path(audit_dir).expanduser().resolve()
    loaded, total = {}, 0

    def read(name):
        nonlocal total
        path = (directory / name).resolve()
        if (
            not path.is_relative_to(directory)
            or not path.is_file()
            or path.stat().st_size > MAX_FILE_BYTES
        ):
            raise ValueError(
                "Semantic artifact is missing, escapes its directory, or exceeds its read bound"
            )
        data = snapshot(path) if snapshot is not None else path.read_bytes()
        total += len(data)
        if len(data) > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("Semantic audit publication exceeds its read bound")
        loaded[name] = data
        return data

    try:
        publication = _object(read("manifest.json"), "publication manifest")
        if publication.get("operation") != AUDIT_OPERATION or set(
            publication.get("files", {})
        ) != set(PUBLICATION_FILES):
            raise ValueError("Semantic audit publication file set or operation differs")
        payloads = {name: read(name) for name in PUBLICATION_FILES}
        if any(
            not _sha(publication["files"][name]) or _digest(data) != publication["files"][name]
            for name, data in payloads.items()
        ):
            raise ValueError("Semantic audit publication artifact checksum differs")
        report = _object(payloads["audit.json"], "audit report")
        specification = {key: report[key] for key in SPECIFICATION_FIELDS}
        if (
            report.get("operation") != AUDIT_OPERATION
            or report.get("version") != AUDIT_VERSION
            or report.get("identity") != fingerprint(specification)
            or publication.get("identity") != report["identity"]
            or report.get("score_artifact_hashes")
            != {name: _digest(payloads[name]) for name in SCORE_FILES}
            or report.get("query_bank_sha256") != _digest(payloads["query-bank.csv"])
            or report.get("review_evidence_sha256") != _digest(payloads["review-evidence.json"])
            or report.get("bank_filtering_applied") is not False
            or report.get("threshold_selected") is not None
        ):
            raise ValueError(
                "Semantic audit identity, score artifact bindings, or operation differs"
            )
        queries = _contract(report, payloads)
        bank, passages, eligible, retained = _inputs(
            report, bank_manifest_data, corpus_data, corpus_manifest_data, train_dev_contents, rows
        )
        reviews, historical, reviewed_pairs = _review_rows(
            payloads["review-evidence.json"],
            eligible,
            retained,
            report["inputs"],
            review_packet_identity,
            review_import_identity,
        )
        expected_qa = {**historical, **retained}
        source_scores, source_windows, by_source = (
            {},
            0,
            Counter(row["source_ids"][0] for row in retained.values()),
        )
        for row in _rows(payloads["passages.jsonl"], "passage scores"):
            identifier = row.get("passage_id")
            if (
                identifier not in eligible
                or identifier in source_scores
                or any(row.get(key) != value for key, value in eligible[identifier].items())
                or row.get("retained_train_dev_qa") != by_source[identifier]
            ):
                raise ValueError(
                    "Semantic passage scores differ from complete prepared development sources"
                )
            source_scores[identifier] = _window_scores(row, eligible[identifier]["text"], queries)
            source_windows += len(row["windows"])
        if set(source_scores) != set(eligible):
            raise ValueError(
                "Semantic passage scores do not cover all prepared development sources"
            )
        scores, all_scores, qa_windows = {}, {}, 0
        for row in _rows(payloads["qas.jsonl"], "QA scores"):
            identifier = row.get("qa_id")
            original = expected_qa.get(identifier)
            if (
                original is None
                or identifier in all_scores
                or any(row.get(key) != value for key, value in original.items())
                or row.get("retained_in_current_train_dev") is not (identifier in retained)
                or row.get("qa_split") not in {"train", "dev"}
            ):
                raise ValueError(
                    "Semantic QA scores differ from retained or verified historical development QA"
                )
            source = row["source_ids"][0]
            text = f"Question: {row['question']}\nAnswer: {row['answer']}"
            if (
                row.get("title") != eligible[source]["title"]
                or row.get("question_char_range") != [10, 10 + len(row["question"])]
                or row.get("answer_char_range") != [len(text) - len(row["answer"]), len(text)]
            ):
                raise ValueError("Semantic question/answer coverage or source title differs")
            qa_max = _window_scores(row, text, queries)
            qa_windows += len(row["windows"])
            passage_max = source_scores[source]
            selected = {"qa": qa_max, "passage": passage_max, "both": min(qa_max, passage_max)}[
                policy
            ]
            item = {
                "qa_max": qa_max,
                "passage_max": passage_max,
                "source_id": source,
                "eligible": selected >= cutoff,
            }
            all_scores[identifier] = item
            if identifier in retained:
                scores[identifier] = item
        if set(all_scores) != set(expected_qa) or set(scores) != set(retained):
            raise ValueError(
                "Semantic QA scores do not cover every retained and historical development row"
            )
        calibration = _object(payloads["calibration.json"], "calibration")
        calibration_pairs = set()
        for judgment in calibration["qa_judgments"]:
            pair = (judgment["review_packet_identity"], judgment["qa_id"])
            if (
                pair not in reviewed_pairs
                or pair in calibration_pairs
                or judgment.get("qa_split") not in {"train", "dev"}
            ):
                raise ValueError("Semantic calibration contains unknown, duplicate, or test QA")
            saved = all_scores[judgment["qa_id"]]
            if any(
                judgment.get(key) != value
                for key, value in {
                    "source_id": saved["source_id"],
                    "qa_max_score": saved["qa_max"],
                    "passage_max_score": saved["passage_max"],
                    "both_min_score": min(saved["qa_max"], saved["passage_max"]),
                }.items()
            ):
                raise ValueError("Semantic calibration scores differ from the verified windows")
            calibration_pairs.add(pair)
        if calibration_pairs != reviewed_pairs:
            raise ValueError("Semantic calibration omits verified human review examples")
        expected_counts = {
            "prepared_passages_total": len(passages),
            "audited_train_dev_passages": len(eligible),
            "heldout_test_passages_excluded": len(passages) - len(eligible),
            "retained_train_dev_qa_scored": len(retained),
            "historical_review_only_qa_scored": len(expected_qa) - len(retained),
            "qa_examples_scored": len(expected_qa),
            "test_questions_read": 0,
            "inputs_truncated": 0,
            "source_windows": source_windows,
            "qa_windows": qa_windows,
            "review_packets": len(reviews),
            "reviewed_qa_ids": len(historical),
        }
        if (
            report.get("counts") != expected_counts
            or report["execution"].get("encoded_rows") != 40 + source_windows + qa_windows
        ):
            raise ValueError(
                "Semantic audit coverage counts differ from its complete score evidence"
            )
        raw_excluded = sorted(key for key, item in scores.items() if not item["eligible"])
        counts = {
            "retained_train_dev_qa": len(scores),
            "raw_eligible_train_dev": len(scores) - len(raw_excluded),
            "raw_below_threshold_train_dev": len(raw_excluded),
            "prepared_passages_at_or_above": sum(
                value >= cutoff for value in source_scores.values()
            ),
            "retained_qa_at_or_above": sum(item["qa_max"] >= cutoff for item in scores.values()),
            "retained_qa_source_at_or_above": sum(
                item["passage_max"] >= cutoff for item in scores.values()
            ),
            "retained_qa_both_at_or_above": sum(
                min(item["qa_max"], item["passage_max"]) >= cutoff for item in scores.values()
            ),
        }
        for name, data in loaded.items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError("Semantic audit artifact moved outside its publication")
            with path.open("rb") as stream:
                if stream.read(len(data) + 1) != data:
                    raise ValueError("Semantic audit changed during verification")
        names = {
            name: "semantic-audit-" + ("report.json" if name == "audit.json" else name)
            for name in loaded
        }
        provenance = {names[name]: data for name, data in loaded.items()}
        provenance["semantic-selection-scores.jsonl"] = b"".join(
            canonical({"qa_id": key, **scores[key]}) for key in sorted(scores)
        )
        return {
            "version": VERSION,
            "audit_identity": report["identity"],
            "audit_manifest_sha256": _digest(loaded["manifest.json"]),
            "parent_bank_identity": bank["identity"],
            "policy": policy,
            "threshold": cutoff,
            "comparison": ">=",
            "scores": scores,
            "raw_excluded_qa_ids": raw_excluded,
            "counts": counts,
            "source_artifact_map": names,
            "provenance": provenance,
            "note": "Saved semantic evidence verified without model inference. Counts precede human/source exclusions "
            "and coverage-orphan handling. Test QA and historical review-only QA are never semantically selected.",
        }
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        UnicodeError,
        struct.error,
        SyntaxError,
    ) as error:
        raise ValueError(f"Malformed saved semantic audit: {error}") from error
