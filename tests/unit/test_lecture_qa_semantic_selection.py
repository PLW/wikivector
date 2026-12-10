"""Saved audit selection is verified without a model import or a teacher call."""

from __future__ import annotations

import csv
import io
import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from experiments.lecture_qa import semantic_selection as selection
from experiments.lecture_qa.bank_revision import verified_review_history
from experiments.lecture_qa.common import canonical, fingerprint, read_json, read_jsonl, write_bytes
from experiments.lecture_qa.review_findings import verify_import
from tests.unit.test_lecture_qa_bank_revision import revision_case


def verification_arguments(case):
    """Exact verified parent bytes for tests and bank-revision integration tests."""
    root = Path(case.config["output_dir"])
    return {
        "bank_manifest_data": (case.bank / "manifest.json").read_bytes(),
        "corpus_data": (root / "corpus/corpus.jsonl").read_bytes(),
        "corpus_manifest_data": (root / "corpus/manifest.json").read_bytes(),
        "train_dev_contents": {
            split: (case.bank / f"{split}.jsonl").read_bytes() for split in ("train", "dev")
        },
        "rows": read_jsonl(case.bank / "all.jsonl"),
        "review_packet_identity": read_json(case.packet_dir / "packet.json")["identity"],
        "review_import_identity": read_json(case.import_dir / "manifest.json")["identity"],
    }


def _test_vectors():
    header = repr({"descr": "<f4", "fortran_order": False, "shape": (40, 768)})
    header += " " * ((16 - (10 + len(header) + 1) % 16) % 16) + "\n"
    values = [value for _ in range(40) for value in [1.0] + [0.0] * 767]
    return (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header.encode()
        + struct.pack("<" + "f" * len(values), *values)
    )


def _windowed(row, text, score, queries):
    """Synthetic complete windows; these controlled scores prove no model quality."""
    windows = []
    start = 0
    while start < len(text):
        end = min(len(text), start + 450)
        if not text[end:].strip():
            end = len(text)
        content = text[start:end]
        scores = [score] * 40
        windows.append(
            {
                "index": len(windows),
                "start_char": start,
                "end_char": end,
                "content_sha256": selection._digest(content.encode()),
                "rendered_sha256": selection._digest(("passage: " + content).encode()),
                "token_count": len(content) + 11,
                "content_tokens": len(content),
                "special_tokens": 2,
                "query_scores": scores,
                "top_matches": selection._top(scores, queries),
            }
        )
        start = end
    return {
        **row,
        "input_sha256": selection._digest(text.encode()),
        "input_characters": len(text),
        "coverage_complete": True,
        "truncated": False,
        "windows": windows,
        "query_scores": [score] * 40,
        "best_window_by_query": [0] * 40,
        "max_score": score,
        "top_matches": selection._top([score] * 40, queries),
    }


def publish_saved_audit(case, output, *, qa_scores=None, passage_scores=None):
    """Publish a complete synthetic v1 fixture; never performs model inference.

    Integration tests can override individual scalar scores to exercise exact
    cutoff and source/QA policies without weakening production verification.
    """
    qa_scores, passage_scores = qa_scores or {}, passage_scores or {}
    arguments = verification_arguments(case)
    bank = json.loads(arguments["bank_manifest_data"])
    passages = {
        row["passage_id"]: row for row in selection._rows(arguments["corpus_data"], "corpus")
    }
    retained = {
        row["qa_id"]: row for row in arguments["rows"] if row["qa_split"] in {"train", "dev"}
    }
    eligible = {
        key: row for key, row in passages.items() if row["source_partition"] in {"train", "dev"}
    }
    histories, _ = verified_review_history(
        case.bank,
        arguments["bank_manifest_data"],
        root=Path(case.config["output_dir"]),
        passages=passages,
        snapshot=lambda path: path.read_bytes(),
    )
    packet, _, assessment, imported = verify_import(case.packet_dir, case.import_dir)
    reviews = histories + [
        {
            "bank_identity": bank["identity"],
            "bank_manifest_sha256": selection._digest(arguments["bank_manifest_data"]),
            "packet": packet,
            "assessment": assessment,
            "imported": imported,
            "evidence_sha256": fingerprint(
                {"packet": packet, "assessment": assessment, "imported": imported}
            ),
        }
    ]
    all_qa = dict(retained)
    for record in reviews:
        for proposal in record["packet"]["proposals"]:
            all_qa[proposal["proposal_id"]] = proposal["raw"]
    query_bytes = (
        Path(__file__).resolve().parents[2] / "docs/modern-ai-query-bank-v1.csv"
    ).read_bytes()
    queries = list(csv.DictReader(io.StringIO(query_bytes.decode())))
    rendered = [
        {
            **row,
            "rendered_input": "query: " + row["text"],
            "token_count": len(row["text"]) + 9,
            "input_ids_sha256": fingerprint(list(row["text"].encode())),
        }
        for row in queries
    ]
    source_counts = Counter(row["source_ids"][0] for row in retained.values())
    source_rows = [
        _windowed(
            {**row, "retained_train_dev_qa": source_counts[key]},
            row["text"],
            passage_scores.get(key, 0.9),
            queries,
        )
        for key, row in sorted(eligible.items())
    ]
    source_by_id = {row["passage_id"]: row for row in source_rows}
    qa_rows = []
    for identifier, row in sorted(all_qa.items()):
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        qa_rows.append(
            _windowed(
                {
                    **row,
                    "title": eligible[row["source_ids"][0]]["title"],
                    "retained_in_current_train_dev": identifier in retained,
                    "question_char_range": [10, 10 + len(row["question"])],
                    "answer_char_range": [len(text) - len(row["answer"]), len(text)],
                },
                text,
                qa_scores.get(identifier, 0.9),
                queries,
            )
        )
    qa_by_id = {row["qa_id"]: row for row in qa_rows}
    calibration_rows = []
    for record in reviews:
        for decision in record["assessment"]["decisions"]:
            identifier, source = decision["proposal_id"], decision["source_id"]
            qa_max, passage_max = (
                qa_by_id[identifier]["max_score"],
                source_by_id[source]["max_score"],
            )
            calibration_rows.append(
                {
                    "review_packet_identity": record["packet"]["identity"],
                    "qa_id": identifier,
                    "source_id": source,
                    "qa_split": qa_by_id[identifier]["qa_split"],
                    "qa_max_score": qa_max,
                    "passage_max_score": passage_max,
                    "both_min_score": min(qa_max, passage_max),
                }
            )
    payloads = {
        "queries.json": canonical(rendered),
        "query-bank.csv": query_bytes,
        "query-vectors.npy": _test_vectors(),
        "passages.jsonl": b"".join(canonical(row) for row in source_rows),
        "qas.jsonl": b"".join(canonical(row) for row in qa_rows),
        "review-evidence.json": canonical(reviews),
        "calibration.json": canonical(
            {"qa_judgments": calibration_rows, "note": "Synthetic test evidence only"}
        ),
    }
    source_windows, qa_windows = (
        sum(len(row["windows"]) for row in source_rows),
        sum(len(row["windows"]) for row in qa_rows),
    )
    inputs = {
        "bank_manifest_sha256": selection._digest(arguments["bank_manifest_data"]),
        "corpus_sha256": selection._digest(arguments["corpus_data"]),
        "corpus_manifest_sha256": selection._digest(arguments["corpus_manifest_data"]),
        **{
            f"{split}_sha256": selection._digest(data)
            for split, data in arguments["train_dev_contents"].items()
        },
    }
    model_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ]
    specification = {
        "version": selection.AUDIT_VERSION,
        "bank_identity": bank["identity"],
        "inputs": inputs,
        "query_bank_sha256": selection._digest(query_bytes),
        "settings": {"thresholds": [0.76]},
        "input_policy": selection.INPUT_POLICY,
        "embedding_specification": selection.EMBEDDING_SPEC,
        "model_cache_manifest": {
            "schema_version": 1,
            "repository": selection.E5_REPOSITORY,
            "revision": selection.E5_REVISION,
            "files": [
                {"schema_version": 1, "path": name, "size_bytes": 1, "sha256": "0" * 64}
                for name in model_files
            ],
        },
        "execution": {
            "backend": "torch-transformers",
            "implementation": selection.E5_IMPLEMENTATION,
            "compute_dtype": "float32",
            "vector_dtype": "float32",
            "normalization": "l2-float32",
            "pooling": "attention-masked-mean-including-special-tokens",
            "truncation": "reject",
            "downloads_attempted": False,
            "encoded_rows": 40 + source_windows + qa_windows,
        },
        "lexical_audit": None,
        "review_evidence_sha256": selection._digest(payloads["review-evidence.json"]),
        "score_artifact_hashes": {name: selection._digest(data) for name, data in payloads.items()},
        "scoring": {
            "query_count": 40,
            "title_in_embedding": False,
            "qa_template": "Question: {question}\\nAnswer: {answer}",
            "window_policy": "complete-disjoint-unicode-token-offsets.v1",
            "window_overlap_characters": 0,
            "truncation": "none; over-bound inputs fail",
            "aggregation": "maximum cosine per independent query over all windows",
            "query_score_order": [row["phrase_id"] for row in queries],
        },
    }
    report = {
        "operation": selection.AUDIT_OPERATION,
        **specification,
        "identity": fingerprint(specification),
        "output": str(output),
        "bank_filtering_applied": False,
        "threshold_selected": None,
        "counts": {
            "prepared_passages_total": len(passages),
            "audited_train_dev_passages": len(eligible),
            "heldout_test_passages_excluded": len(passages) - len(eligible),
            "retained_train_dev_qa_scored": len(retained),
            "historical_review_only_qa_scored": len(all_qa) - len(retained),
            "qa_examples_scored": len(all_qa),
            "test_questions_read": 0,
            "inputs_truncated": 0,
            "source_windows": source_windows,
            "qa_windows": qa_windows,
            "review_packets": len(reviews),
            "reviewed_qa_ids": len(
                {
                    item["proposal_id"]
                    for record in reviews
                    for item in record["packet"]["proposals"]
                }
            ),
        },
    }
    payloads.update(
        {
            "audit.json": canonical(report),
            "qa-scores.csv": b"synthetic test CSV\n",
            "passage-scores.csv": b"synthetic test CSV\n",
        }
    )
    payloads["manifest.json"] = canonical(
        {
            "operation": selection.AUDIT_OPERATION,
            "identity": report["identity"],
            "files": {name: selection._digest(data) for name, data in payloads.items()},
        }
    )
    for name, data in payloads.items():
        write_bytes(Path(output) / name, data)
    return Path(output)


def _reseal(directory, *, mutation=None):
    """Adversarial tests repair outer hashes so inner contract checks are exercised."""
    report = read_json(directory / "audit.json")
    if mutation:
        mutation(report)
    report["score_artifact_hashes"] = {
        name: selection._digest((directory / name).read_bytes()) for name in selection.SCORE_FILES
    }
    report["query_bank_sha256"] = selection._digest((directory / "query-bank.csv").read_bytes())
    report["review_evidence_sha256"] = selection._digest(
        (directory / "review-evidence.json").read_bytes()
    )
    report["identity"] = fingerprint({key: report[key] for key in selection.SPECIFICATION_FIELDS})
    (directory / "audit.json").write_bytes(canonical(report))
    publication = {
        "operation": selection.AUDIT_OPERATION,
        "identity": report["identity"],
        "files": {
            name: selection._digest((directory / name).read_bytes())
            for name in selection.PUBLICATION_FILES
        },
    }
    (directory / "manifest.json").write_bytes(canonical(publication))


def test_exact_cutoff_is_inclusive_and_qa_source_policies_are_independent(tmp_path):
    case = revision_case(tmp_path)
    train = [row for row in case.rows if row["qa_split"] == "train"]
    boundary, low_qa = train[:2]
    low_source = train[-1]["source_ids"][0]
    directory = publish_saved_audit(
        case,
        tmp_path / "semantic",
        qa_scores={boundary["qa_id"]: 0.76, low_qa["qa_id"]: 0.759},
        passage_scores={low_source: 0.75},
    )
    arguments = verification_arguments(case)
    both = selection.verify_semantic_selection(directory, **arguments, threshold=0.76)
    assert both["scores"][boundary["qa_id"]]["eligible"]
    assert not both["scores"][low_qa["qa_id"]]["eligible"]
    assert not both["scores"][train[-1]["qa_id"]]["eligible"]
    qa = selection.verify_semantic_selection(directory, **arguments, threshold=0.76, policy="qa")
    passage = selection.verify_semantic_selection(
        directory, **arguments, threshold=0.76, policy="passage"
    )
    assert qa["scores"][train[-1]["qa_id"]]["eligible"]
    assert passage["scores"][low_qa["qa_id"]]["eligible"]
    assert (
        both["counts"]["raw_eligible_train_dev"] + len(both["raw_excluded_qa_ids"])
        == both["counts"]["retained_train_dev_qa"]
    )
    assert "semantic-audit-manifest.json" in both["provenance"]
    assert "semantic-selection-scores.jsonl" in both["provenance"]
    assert all(row["qa_split"] != "test" for row in case.rows if row["qa_id"] in both["scores"])


def test_verifier_import_and_operation_require_only_stdlib(tmp_path):
    case = revision_case(tmp_path)
    directory = publish_saved_audit(case, tmp_path / "semantic")
    arguments = verification_arguments(case)
    payload_path = tmp_path / "arguments.json"
    serializable = {
        key: value
        for key, value in arguments.items()
        if key
        not in {"bank_manifest_data", "corpus_data", "corpus_manifest_data", "train_dev_contents"}
    }
    for key in ("bank_manifest_data", "corpus_data", "corpus_manifest_data"):
        serializable[key] = arguments[key].decode()
    serializable["train_dev_contents"] = {
        key: value.decode() for key, value in arguments["train_dev_contents"].items()
    }
    payload_path.write_bytes(canonical(serializable))
    code = """import builtins, json, pathlib, sys
old = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy','torch','transformers','pydantic','huggingface_hub','wikivector'}:
        raise AssertionError('Model dependency imported: ' + name)
    return old(name, *args, **kwargs)
builtins.__import__ = guarded
from experiments.lecture_qa.semantic_selection import verify_semantic_selection
arguments=json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ('bank_manifest_data','corpus_data','corpus_manifest_data'): arguments[key]=arguments[key].encode()
arguments['train_dev_contents']={key:value.encode() for key,value in arguments['train_dev_contents'].items()}
result=verify_semantic_selection(pathlib.Path(sys.argv[2]), threshold=.76, **arguments)
assert result['counts']['raw_below_threshold_train_dev']==0
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(payload_path), str(directory)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert result.returncode == 0, result.stderr


def test_actual_audit_producer_is_compatible_with_saved_evidence_verifier(tmp_path, monkeypatch):
    """Exercise real audit serialization with synthetic inference, no model download."""
    from types import SimpleNamespace

    from experiments.lecture_qa import semantic_audit
    from tests.unit.test_lecture_qa_semantic_audit import OfflineEncoder

    case = revision_case(tmp_path)
    fixture = publish_saved_audit(case, tmp_path / "fixture")
    contract = read_json(fixture / "audit.json")

    def load(cache_dir, **kwargs):
        encoder = OfflineEncoder(kwargs["input_policy"])
        encoder.model_manifest = SimpleNamespace(
            model_dump=lambda **_: contract["model_cache_manifest"]
        )
        encoder.execution_report = lambda: {
            **contract["execution"],
            "encoded_rows": len(encoder.seen),
        }
        return encoder

    monkeypatch.setattr(semantic_audit.E5Encoder, "from_cache", load)
    produced = semantic_audit.audit_semantic_relevance(
        case.config,
        case.bank,
        cache_dir=tmp_path / "offline-model-cache",
        device="cpu",
        review_packet_dir=case.packet_dir,
        review_import_dir=case.import_dir,
    )
    verified = selection.verify_semantic_selection(
        Path(produced["output"]), threshold=0.76, **verification_arguments(case)
    )
    assert verified["audit_identity"] == produced["identity"]
    assert (
        verified["counts"]["retained_train_dev_qa"]
        == produced["counts"]["retained_train_dev_qa_scored"]
    )


def test_historical_review_only_rows_cannot_be_reintroduced_as_retained(tmp_path):
    from types import SimpleNamespace

    from tests.unit.test_lecture_qa_semantic_audit import _revised_with_second_review

    original, bank, _, packet, imported = _revised_with_second_review(tmp_path)
    case = SimpleNamespace(
        config=original.config, bank=bank, packet_dir=packet, import_dir=imported
    )
    directory = publish_saved_audit(case, tmp_path / "semantic")
    arguments = verification_arguments(case)
    verified = selection.verify_semantic_selection(directory, threshold=0.76, **arguments)
    assert not original.excluded_ids & set(verified["scores"])
    path = directory / "qas.jsonl"
    rows = read_jsonl(path)
    removed = next(row for row in rows if row["qa_id"] in original.excluded_ids)
    assert removed["retained_in_current_train_dev"] is False
    removed["retained_in_current_train_dev"] = True
    path.write_bytes(b"".join(canonical(row) for row in rows))
    _reseal(directory)
    with pytest.raises(ValueError, match="historical"):
        selection.verify_semantic_selection(directory, threshold=0.76, **arguments)


@pytest.mark.parametrize(
    "damage",
    [
        "outer_hash",
        "query_bytes",
        "model",
        "input_policy",
        "aggregation",
        "parent_hash",
        "current_review",
    ],
)
def test_publication_contract_and_parent_binding_reject_tampering(tmp_path, damage):
    case = revision_case(tmp_path)
    directory = publish_saved_audit(case, tmp_path / "semantic")
    arguments = verification_arguments(case)
    if damage == "outer_hash":
        (directory / "qa-scores.csv").write_text("changed")
    elif damage == "query_bytes":
        path = directory / "query-vectors.npy"
        data = bytearray(path.read_bytes())
        data[-4:] = struct.pack("<f", float("nan"))
        path.write_bytes(data)
        _reseal(directory)
    elif damage == "current_review":
        arguments["review_import_identity"] = "0" * 64
    else:

        def edit(report):
            if damage == "model":
                report["embedding_specification"]["model_revision"] = "0" * 40
            if damage == "input_policy":
                report["input_policy"]["include_title"] = True
            if damage == "aggregation":
                report["scoring"]["aggregation"] = "mean"
            if damage == "parent_hash":
                report["inputs"]["train_sha256"] = "0" * 64

        _reseal(directory, mutation=edit)
    with pytest.raises(ValueError):
        selection.verify_semantic_selection(directory, **arguments, threshold=0.76)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "duplicate",
        "max",
        "nan",
        "range",
        "bool",
        "window_max",
        "coverage",
        "rendering",
        "answer",
        "source",
        "test",
        "historical_retained",
    ],
)
def test_score_rows_are_verified_beyond_outer_checksums(tmp_path, damage):
    case = revision_case(tmp_path)
    directory = publish_saved_audit(case, tmp_path / "semantic")
    path = directory / "qas.jsonl"
    rows = read_jsonl(path)
    row = rows[0]
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows.append(dict(row))
    elif damage == "max":
        row["max_score"] = 0.99
    elif damage == "nan":
        row["query_scores"][0] = float("nan")
    elif damage == "range":
        row["windows"][0]["query_scores"][0] = 1.01
    elif damage == "bool":
        row["max_score"] = True
    elif damage == "window_max":
        row["windows"][0]["query_scores"] = [0.2] * 40
    elif damage == "coverage":
        row["windows"][0]["end_char"] -= 1
    elif damage == "rendering":
        row["windows"][0]["rendered_sha256"] = "0" * 64
    elif damage == "answer":
        row["answer"] += " Invented trailing facts."
    elif damage == "source":
        row["source_ids"] = ["wrong-passage"]
    elif damage == "test":
        row["qa_split"] = "test"
    elif damage == "historical_retained":
        row["retained_in_current_train_dev"] = False
    path.write_bytes(b"".join((json.dumps(item) + "\n").encode() for item in rows))
    _reseal(directory)
    with pytest.raises(ValueError):
        selection.verify_semantic_selection(
            directory, **verification_arguments(case), threshold=0.76
        )


def test_saved_summary_cannot_replace_recomputed_counts(tmp_path):
    case = revision_case(tmp_path)
    directory = publish_saved_audit(case, tmp_path / "semantic")
    _reseal(
        directory,
        mutation=lambda report: report["counts"].update(retained_train_dev_qa_scored=2502),
    )
    with pytest.raises(ValueError, match="counts"):
        selection.verify_semantic_selection(
            directory, **verification_arguments(case), threshold=0.76
        )


def test_artifact_symlink_escape_is_rejected_before_reading_outside(tmp_path):
    case = revision_case(tmp_path)
    directory = publish_saved_audit(case, tmp_path / "semantic")
    path = directory / "qas.jsonl"
    outside = tmp_path / "outside.jsonl"
    path.rename(outside)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        selection.verify_semantic_selection(
            directory, **verification_arguments(case), threshold=0.76
        )


@pytest.mark.parametrize("threshold", [True, float("inf"), float("nan"), -1.1, 1.01, "0.76"])
def test_invalid_threshold_fails_before_reading_audit(tmp_path, threshold):
    with pytest.raises(ValueError, match="threshold"):
        selection.verify_semantic_selection(
            tmp_path / "missing",
            threshold=threshold,
            bank_manifest_data=b"",
            corpus_data=b"",
            corpus_manifest_data=b"",
            train_dev_contents={},
            rows=[],
        )
