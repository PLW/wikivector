"""Offline E5 diagnostics for saved train/dev passages, QA, and human reviews.

Similarity is evidence to inspect, not a relevance probability or approval. The
forty topic phrases remain separate vectors. Every character of a source or QA
is covered by bounded token-aware windows; titles never boost the embeddings.
"""

from __future__ import annotations

import io
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from wikivector.campaign_queries import _parse_bank
from wikivector.embedding.e5 import E5Encoder, e5_specification
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError
from wikivector.embedding.tokenization import validate_offsets
from wikivector.protocols import validate_encoder_output

from .bank_revision import verified_review_history
from .common import canonical, fingerprint
from .data import _json, canonical_json, normalize_passage, validate_qa
from .relevance_audit import _csv, _digest, _progress, _rows
from .review_findings import IMPORT_FILES, _bank_review_rows, verify_import
from .review_import import _publish_import

VERSION = "lecture-qa-semantic-audit.v1"
DEFAULT_QUERY_BANK = Path(__file__).resolve().parents[2] / "docs/modern-ai-query-bank-v1.csv"
DEFAULT_THRESHOLDS = (0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82)
SCOPE = (
    "Offline semantic diagnostics for prepared train/dev passages, retained train/dev QA, "
    "and verified historical train/dev review examples. Test questions are never read; "
    "held-out test articles are excluded from encoding and output. No data is filtered "
    "or approved, no teacher/API requests or model downloads are made."
)
CALIBRATION_NOTE = (
    "These are descriptive agreements with selected development reviews, not independent "
    "accuracy, corpus precision, or recall estimates. Review strata, article caps, and prior "
    "review exclusions affect selection. QA acceptance combines relevance and other quality "
    "requirements; usefulness and source suitability are reported separately. A missing "
    "quality score is unknown. Thresholds are a diagnostic grid; none is selected here."
)


def _settings(config: dict, thresholds) -> dict:
    settings = {
        "thresholds": list(DEFAULT_THRESHOLDS),
        "max_text_bytes": 1024 * 1024,
        "max_windows_per_text": 256,
        "max_records": 100000,
        "max_file_bytes": 256 * 1024 * 1024,
        **config.get("semantic_audit", {}),
    }
    if set(settings) != {
        "thresholds",
        "max_text_bytes",
        "max_windows_per_text",
        "max_records",
        "max_file_bytes",
    }:
        raise ValueError("Unknown semantic_audit setting")
    if thresholds is not None:
        settings["thresholds"] = list(thresholds)
    values = settings["thresholds"]
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= 101
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1
            for value in values
        )
        or len(set(values)) != len(values)
    ):
        raise ValueError("Semantic thresholds must be distinct finite scores in [-1, 1]")
    settings["thresholds"] = sorted(float(value) for value in values)
    for name, maximum in (
        ("max_text_bytes", 16 * 1024 * 1024),
        ("max_windows_per_text", 4096),
        ("max_records", 1000000),
        ("max_file_bytes", 2 * 1024**3),
    ):
        if type(settings[name]) is not int or not 1 <= settings[name] <= maximum:
            raise ValueError(f"semantic_audit.{name} must be an integer from 1 to {maximum}")
    return settings


def _development_inputs(config, bank, snapshot, settings):
    """Use the same corpus integrity boundary as the lexical audit; never open test QA."""
    root = Path(config["output_dir"]).expanduser().resolve()
    manifest_bytes = snapshot(bank / "manifest.json")
    manifest = _json(manifest_bytes)
    corpus_bytes = snapshot(root / "corpus/corpus.jsonl")
    corpus_manifest_bytes = snapshot(root / "corpus/manifest.json")
    corpus_manifest = _json(corpus_manifest_bytes)
    reference = corpus_manifest.get("corpus", {})
    if (
        corpus_manifest.get("schema_version") != 1
        or corpus_manifest.get("operation") != "prepare-lecture-qa-corpus"
        or reference.get("path") != "corpus.jsonl"
        or reference.get("sha256") != _digest(corpus_bytes)
        or reference.get("size_bytes") != len(corpus_bytes)
        or manifest.get("corpus_sha256") != _digest(corpus_bytes)
        or corpus_manifest.get("corpus_id")
        != _digest(
            canonical_json(
                {key: value for key, value in corpus_manifest.items() if key != "corpus_id"}
            )
        )
    ):
        raise ValueError("Prepared corpus or manifest differs from the frozen bank")
    corpus_rows = _rows(corpus_bytes, "corpus")
    if reference.get("rows") != len(corpus_rows) or len(corpus_rows) > settings["max_records"]:
        raise ValueError("Prepared corpus row count differs or exceeds the audit bound")
    passages, partitions = {}, {}
    for row in corpus_rows:
        checked = normalize_passage(row)
        identifier, partition = row["passage_id"], row.get("source_partition")
        if (
            identifier in passages
            or partition not in {"train", "dev", "test"}
            or any(row.get(key) != value for key, value in checked.items())
            or partitions.setdefault(row["document_id"], partition) != partition
        ):
            raise ValueError("Prepared corpus has inconsistent passages or article partitions")
        passages[identifier] = row
    inputs = {
        "bank_manifest_sha256": _digest(manifest_bytes),
        "corpus_sha256": _digest(corpus_bytes),
        "corpus_manifest_sha256": _digest(corpus_manifest_bytes),
    }
    rows, question_ids = {}, set()
    for split in ("train", "dev"):
        payload = snapshot(bank / f"{split}.jsonl")
        inputs[f"{split}_sha256"] = _digest(payload)
        if manifest.get("files", {}).get(split) != _digest(payload):
            raise ValueError(f"Frozen bank {split} checksum differs")
        for row in _rows(payload, split):
            ids = row.get("source_ids")
            if (
                row.get("qa_split") != split
                or row.get("source_partition") not in {"train", "dev"}
                or not isinstance(ids, list)
                or len(ids) != 1
                or ids[0] not in passages
                or passages[ids[0]]["source_partition"] not in {"train", "dev"}
            ):
                raise ValueError("Semantic audit requires train/dev QA with one train/dev source")
            checked = validate_qa(row, passages[ids[0]], **config["qa"])
            if (
                any(row.get(key) != value for key, value in checked.items())
                or row["qa_id"] in rows
                or row["question_sha256"] in question_ids
            ):
                raise ValueError("QA identity, partition, or content differs from its source")
            rows[row["qa_id"]] = row
            question_ids.add(row["question_sha256"])
    if not rows or len(rows) > settings["max_records"]:
        raise ValueError("No train/dev QA is available or its count exceeds the audit bound")
    return root, manifest_bytes, manifest, corpus_manifest, passages, rows, inputs


def _reviews(config, bank, manifest_bytes, root, passages, rows, snapshot, packet_dir, import_dir):
    records, _ = verified_review_history(
        bank, manifest_bytes, root=root, passages=passages, snapshot=snapshot
    )
    manifest = _json(manifest_bytes)
    if (packet_dir is None) != (import_dir is None):
        raise ValueError("Supply both a review packet and its imported judgments")
    if packet_dir is not None:
        packet_dir, import_dir = Path(packet_dir).resolve(), Path(import_dir).resolve()
        # Snapshot before verification; all are rechecked before publication.
        for name in ("manifest.json", "packet.json", "rubric.json", "index.html"):
            snapshot(packet_dir / name)
        for name in ("manifest.json", *IMPORT_FILES):
            snapshot(import_dir / name)
        packet, _, assessment, imported = verify_import(packet_dir, import_dir)
        if (
            packet["bank_identity"] != manifest["identity"]
            or packet["input_files"]["bank_manifest_sha256"] != _digest(manifest_bytes)
            or packet["input_files"]["corpus_sha256"] != manifest["corpus_sha256"]
        ):
            raise ValueError("Current semantic review does not describe this frozen bank")
        for proposal in packet["proposals"]:
            if rows.get(proposal["proposal_id"]) != proposal["raw"]:
                raise ValueError("Current review QA differs from retained development data")
        records.append(
            {
                "bank_identity": manifest["identity"],
                "bank_manifest_sha256": _digest(manifest_bytes),
                "packet": packet,
                "assessment": assessment,
                "imported": imported,
                "evidence_sha256": fingerprint(
                    {"packet": packet, "assessment": assessment, "imported": imported}
                ),
            }
        )
    seen_reviews, seen_labels = set(), {}
    for record in records:
        packet = record["packet"]
        _bank_review_rows(packet)
        if packet["identity"] in seen_reviews:
            raise ValueError("The same review packet was supplied more than once")
        seen_reviews.add(packet["identity"])
        for source in packet["sources"]:
            original = passages.get(source["source_id"])
            if (
                original is None
                or original["source_partition"] not in {"train", "dev"}
                or any(source.get(key) != value for key, value in original.items())
            ):
                raise ValueError("Reviewed source differs from the prepared train/dev corpus")
        for proposal in packet["proposals"]:
            row = proposal["raw"]
            checked = validate_qa(row, passages[proposal["source_id"]], **config["qa"])
            if any(row.get(key) != value for key, value in checked.items()):
                raise ValueError("Reviewed QA identity or partition differs from its source")
            # The verified review binds exact frozen QA bytes. Reject inconsistent
            # copies across review rounds without interpreting a changed judgment.
            if row["qa_id"] in rows and rows[row["qa_id"]] != row:
                raise ValueError("Reviewed QA differs from retained development data")
        for decision in record["assessment"]["decisions"]:
            key = decision["proposal_id"]
            signature = {
                field: decision.get(field) for field in ("disposition", "scores", "flags", "notes")
            }
            if key in seen_labels and seen_labels[key] != signature:
                raise ValueError("Conflicting human judgments require explicit reconciliation")
            seen_labels[key] = signature
    return records


def _lexical(directory, inputs, manifest, passages, rows, snapshot):
    if directory is None:
        return {}, {}, None
    directory = Path(directory).expanduser().resolve()
    publication = _json(snapshot(directory / "manifest.json"))
    payloads = {}
    for name in ("audit.json", "passages.jsonl", "qas.jsonl", "previous-review.json"):
        payloads[name] = snapshot(directory / name)
        if publication.get("files", {}).get(name) != _digest(payloads[name]):
            raise ValueError("Lexical audit checksum differs")
    report = _json(payloads["audit.json"])
    if (
        report.get("operation") != "audit-qa-relevance"
        or publication.get("identity") != report.get("identity")
        or report.get("identity")
        != fingerprint(
            {
                key: report.get(key)
                for key in (
                    "version",
                    "bank_identity",
                    "inputs",
                    "policy_identity",
                    "settings",
                    "prior_review_identity",
                    "archive_match_lookup",
                )
            }
        )
        or report.get("bank_identity") != manifest["identity"]
        or any(report.get("inputs", {}).get(key) != value for key, value in inputs.items())
    ):
        raise ValueError("Lexical audit does not describe the current bank and corpus")
    source_triage, qa_triage = {}, {}
    for row in _rows(payloads["passages.jsonl"], "lexical passages"):
        original = passages.get(row.get("passage_id"))
        if (
            original is None
            or original["source_partition"] not in {"train", "dev"}
            or any(row.get(key) != value for key, value in original.items())
            or row["passage_id"] in source_triage
        ):
            raise ValueError("Lexical passage content differs from prepared development data")
        source_triage[row["passage_id"]] = row["triage"]
    if set(source_triage) != {
        key for key, row in passages.items() if row["source_partition"] in {"train", "dev"}
    }:
        raise ValueError("Lexical audit does not cover every prepared development passage")
    for row in _rows(payloads["qas.jsonl"], "lexical QA"):
        original = rows.get(row.get("qa_id"))
        if original is None or any(
            row.get(key) != original.get(key)
            for key in ("question", "answer", "qa_split", "source_ids", "document_id")
        ):
            raise ValueError("Lexical QA differs from retained development data")
        if row["qa_id"] in qa_triage:
            raise ValueError("Duplicate lexical QA")
        qa_triage[row["qa_id"]] = row["triage"]
    if set(qa_triage) != set(rows):
        raise ValueError("Lexical audit does not cover every retained development QA")
    for row in _json(payloads["previous-review.json"]).get("examples", []):
        qa_triage.setdefault(row["qa_id"], row["triage"])
    return (
        source_triage,
        qa_triage,
        {
            "identity": report["identity"],
            "manifest_sha256": _digest(snapshot(directory / "manifest.json")),
            "sampling": report.get("sampling"),
        },
    )


def _windows(text: str, builder: EmbeddingInputBuilder, settings: dict):
    """Partition exact Unicode content; never decode tokens or silently truncate."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Semantic input must contain nonempty text")
    if len(text.encode()) > settings["max_text_bytes"]:
        raise ValueError("Semantic input exceeds max_text_bytes; nothing was truncated")
    result, start = [], 0
    while start < len(text):
        if len(result) >= settings["max_windows_per_text"]:
            raise ValueError("Semantic input exceeds max_windows_per_text; nothing was truncated")
        end = len(text)
        try:
            prepared = builder.render_passage(text[start:end], title="")
        except InputTooLongError:
            offsets = validate_offsets(text[start:], builder.tokenizer.offsets(text[start:]))
            # Leave room for role prefix and specials, then verify the exact
            # concatenation. Token counts need not be additive at a boundary.
            candidates = sorted({end for _, end in offsets})
            index = min(len(candidates), builder.policy.max_tokens) - 1
            while index >= 0:
                end = start + candidates[index]
                if not text[end:].strip():
                    end = len(text)
                try:
                    prepared = builder.render_passage(text[start:end], title="")
                    break
                except InputTooLongError:
                    index -= 1
            else:
                raise ValueError("No complete nonempty semantic window fits the encoder") from None
        result.append(
            (
                prepared,
                {
                    "index": len(result),
                    "start_char": start,
                    "end_char": end,
                    "content_sha256": _digest(text[start:end].encode()),
                    "rendered_sha256": _digest(prepared.text.encode()),
                    "token_count": prepared.token_count,
                    "content_tokens": prepared.content_tokens,
                    "special_tokens": prepared.special_tokens,
                },
            )
        )
        start = end
    return result


def _matches(scores, phrases, limit=3):
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], phrases[index].phrase_id))
    return [
        {
            "phrase_id": phrases[index].phrase_id,
            "group_id": phrases[index].group_id,
            "score": float(scores[index]),
        }
        for index in order[:limit]
    ]


def _score(records, encoder, query_vectors, phrases, settings, batch_size, event):
    """Batch across record boundaries so short inputs fill GPU batches too."""
    output, pending = [], []

    def flush():
        if not pending:
            return
        vectors = encoder.encode_prepared([item[1] for item in pending])
        validate_encoder_output(
            vectors, specification=encoder.specification, expected_rows=len(pending)
        )
        similarities = np.clip(vectors @ query_vectors.T, -1.0, 1.0)
        for (target, _, window), values in zip(pending, similarities, strict=True):
            window["query_scores"] = [float(value) for value in values]
            window["top_matches"] = _matches(values, phrases)
            output[target]["windows"].append(window)
        pending.clear()

    for index, (row, text) in enumerate(records):
        windows = _windows(text, encoder.builder, settings)
        output.append(
            {
                **row,
                "input_sha256": _digest(text.encode()),
                "input_characters": len(text),
                "coverage_complete": True,
                "truncated": False,
                "windows": [],
            }
        )
        for prepared, window in windows:
            pending.append((index, prepared, window))
            if len(pending) == batch_size:
                flush()
        if (index + 1) % 250 == 0:
            _progress(event, records=index + 1, total=len(records))
    flush()
    for row in output:
        scores = np.asarray([item["query_scores"] for item in row["windows"]], dtype=np.float32)
        maximum = scores.max(axis=0)
        row["query_scores"] = [float(value) for value in maximum]
        row["best_window_by_query"] = [int(value) for value in scores.argmax(axis=0)]
        row["max_score"] = float(maximum.max())
        row["top_matches"] = _matches(maximum, phrases)
    return output


def _grid(rows, thresholds, score_fields, label_field):
    """Counts are sample agreement, deliberately not precision/recall estimates."""
    result = []
    for field in score_fields:
        for threshold in thresholds:
            counts = Counter((row[label_field], row[field] >= threshold) for row in rows)
            result.append(
                {
                    "score": field,
                    "threshold": threshold,
                    "examples": len(rows),
                    "positive_at_or_above": counts[("positive", True)],
                    "positive_below": counts[("positive", False)],
                    "negative_at_or_above": counts[("negative", True)],
                    "negative_below": counts[("negative", False)],
                    "unrated_at_or_above": counts[("unrated", True)],
                    "unrated_below": counts[("unrated", False)],
                }
            )
    return result


def _coverage_grid(sources, qas, thresholds):
    """Describe threshold size effects without applying the threshold or predicting quality."""
    by_source = {row["passage_id"]: row["max_score"] for row in sources}
    retained = [row for row in qas if row["retained_in_current_train_dev"]]
    rows = []
    for threshold in thresholds:
        rows.append(
            {
                "threshold": threshold,
                "prepared_passages_at_or_above": sum(
                    row["max_score"] >= threshold for row in sources
                ),
                "retained_qa_at_or_above": sum(row["max_score"] >= threshold for row in retained),
                "retained_qa_source_at_or_above": sum(
                    by_source[row["source_ids"][0]] >= threshold for row in retained
                ),
                "retained_qa_both_at_or_above": sum(
                    min(row["max_score"], by_source[row["source_ids"][0]]) >= threshold
                    for row in retained
                ),
            }
        )
    return {
        "note": "Counts describe candidate size only; no filtering or quality estimate is performed.",
        "prepared_passages": len(sources),
        "retained_qa": len(retained),
        "thresholds": rows,
    }


def _calibration(reviews, sources, qas, lexical, thresholds):
    source_by_id = {row["passage_id"]: row for row in sources}
    qa_by_id = {row["qa_id"]: row for row in qas}
    review_rows, source_rows, groups = [], [], []
    for record in reviews:
        packet, assessment = record["packet"], record["assessment"]
        _, proposals = _bank_review_rows(packet)
        current_rows, current_sources = [], []
        for decision in assessment["decisions"]:
            identifier, source_id = decision["proposal_id"], decision["source_id"]
            qa_score, passage_score = (
                qa_by_id[identifier]["max_score"],
                source_by_id[source_id]["max_score"],
            )
            scores, flags = decision["scores"], decision["flags"]
            defects = [
                field
                for field in ("correctness_0_2", "support_0_2", "clarity_0_2")
                if field in scores and scores[field] < 2
            ]
            defects += [field for field, value in flags.items() if value == "yes"]
            usefulness = scores.get("usefulness_0_2")
            row = {
                "review_packet_identity": packet["identity"],
                "qa_id": identifier,
                "source_id": source_id,
                "qa_split": proposals[identifier]["raw"]["qa_split"],
                "document_id": proposals[identifier]["raw"]["document_id"],
                "decision": decision["disposition"],
                "scores": scores,
                "flags": flags,
                "notes": decision["notes"],
                "recorded_quality_defects": defects,
                "missing_quality_scores": [
                    field
                    for field in ("correctness_0_2", "support_0_2", "clarity_0_2")
                    if field not in scores
                ],
                "acceptance_label": {"accept": "positive", "reject": "negative"}.get(
                    decision["disposition"], "unrated"
                ),
                "usefulness_label": "unrated"
                if usefulness is None
                else "positive"
                if usefulness >= 1
                else "negative",
                "retained_in_current_train_dev": qa_by_id[identifier][
                    "retained_in_current_train_dev"
                ],
                "lexical_stratum": lexical.get(identifier, {}).get("stratum", "unavailable"),
                "qa_max_score": qa_score,
                "passage_max_score": passage_score,
                "both_min_score": min(qa_score, passage_score),
            }
            current_rows.append(row)
        for judgment in assessment["sources"]:
            source = source_by_id[judgment["source_id"]]
            current_sources.append(
                {
                    "review_packet_identity": packet["identity"],
                    **judgment,
                    "passage_max_score": source["max_score"],
                    "suitability_label": {"suitable": "positive", "unusable": "negative"}.get(
                        judgment["suitability"], "unrated"
                    ),
                }
            )
        channels = ("qa_max_score", "passage_max_score", "both_min_score")
        groups.append(
            {
                "review_packet_identity": packet["identity"],
                "review_import_identity": record["imported"]["identity"],
                "review_complete": assessment["review_complete"],
                "sampling": packet.get("sampling"),
                "qa_examples": len(current_rows),
                "sources": len(current_sources),
                "decision_counts": dict(Counter(row["decision"] for row in current_rows)),
                "decisions_by_lexical_stratum": {
                    stratum: dict(
                        Counter(
                            row["decision"]
                            for row in current_rows
                            if row["lexical_stratum"] == stratum
                        )
                    )
                    for stratum in sorted({row["lexical_stratum"] for row in current_rows})
                },
                "acceptance_agreement": _grid(
                    current_rows, thresholds, channels, "acceptance_label"
                ),
                "usefulness_agreement": _grid(
                    current_rows, thresholds, channels, "usefulness_label"
                ),
                "usefulness_without_recorded_quality_defects": _grid(
                    [row for row in current_rows if not row["recorded_quality_defects"]],
                    thresholds,
                    channels,
                    "usefulness_label",
                ),
                "source_suitability_agreement": _grid(
                    current_sources, thresholds, ("passage_max_score",), "suitability_label"
                ),
            }
        )
        review_rows.extend(current_rows)
        source_rows.extend(current_sources)
    return {
        "note": CALIBRATION_NOTE,
        "threshold_selected": None,
        "reviews": groups,
        "qa_judgments": review_rows,
        "source_judgments": source_rows,
    }


def audit_semantic_relevance(
    config: dict[str, Any],
    bank_dir: Path,
    *,
    cache_dir: Path,
    query_bank_path: Path = DEFAULT_QUERY_BANK,
    lexical_audit_dir: Path | None = None,
    review_packet_dir: Path | None = None,
    review_import_dir: Path | None = None,
    output: Path | None = None,
    device: str = "cuda",
    batch_size: int = 32,
    cpu_threads: int | None = None,
    thresholds=None,
) -> dict[str, Any]:
    """Publish semantic evidence and calibrated-label diagnostics without filtering."""
    settings = _settings(config, thresholds)
    if device not in {"cpu", "cuda"} or type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise ValueError("Semantic device must be cpu/cuda and batch_size from 1 to 256")
    bank = Path(bank_dir).expanduser().resolve()
    snapshots = {}

    def snapshot(path):
        path = Path(path).resolve()
        with path.open("rb") as stream:
            data = stream.read(settings["max_file_bytes"] + 1)
        if len(data) > settings["max_file_bytes"]:
            raise ValueError(f"Semantic audit input exceeds max_file_bytes: {path.name}")
        if path in snapshots and snapshots[path] != data:
            raise ValueError("Frozen semantic input changed while reading")
        snapshots[path] = data
        return data

    root, manifest_bytes, manifest, corpus_manifest, passages, retained, inputs = (
        _development_inputs(config, bank, snapshot, settings)
    )
    reviews = _reviews(
        config,
        bank,
        manifest_bytes,
        root,
        passages,
        retained,
        snapshot,
        review_packet_dir,
        review_import_dir,
    )
    source_triage, qa_triage, lexical_ref = _lexical(
        lexical_audit_dir, inputs, manifest, passages, retained, snapshot
    )
    query_bytes = snapshot(Path(query_bank_path).expanduser().resolve())
    phrases = _parse_bank(query_bytes)
    if len(phrases) != 40:
        raise ValueError("The modern-AI semantic audit requires forty separate topical queries")
    all_qa = dict(retained)
    for record in reviews:
        for proposal in record["packet"]["proposals"]:
            if (
                proposal["proposal_id"] in all_qa
                and all_qa[proposal["proposal_id"]] != proposal["raw"]
            ):
                raise ValueError("Reviewed QA content differs across verified review rounds")
            all_qa[proposal["proposal_id"]] = proposal["raw"]
    if len(all_qa) > settings["max_records"]:
        raise ValueError("Semantic QA plus historical reviews exceed max_records")
    eligible = {
        key: row for key, row in passages.items() if row["source_partition"] in {"train", "dev"}
    }
    source_counts = Counter(row["source_ids"][0] for row in retained.values())
    metadata = corpus_manifest.get("source_metadata", {})
    traces = {
        row["passage_id"]: row
        for row in metadata.get("excerpt_provenance", [])
        if row.get("passage_id") in eligible
    }
    protected = [bank, root / "corpus"] + [
        Path(path).resolve()
        for path in (lexical_audit_dir, review_packet_dir, review_import_dir)
        if path is not None
    ]
    if output is not None:
        destination = Path(output).expanduser().resolve()
        if any(
            destination == path or path in destination.parents or destination in path.parents
            for path in protected
        ):
            raise ValueError(
                "Semantic output must be separate from frozen inputs and review directories"
            )
    policy = InputPolicy(include_title=False, include_section_path=False, metadata_max_tokens=0)
    _progress(
        "semantic_audit_loading_encoder",
        device=device,
        passages=len(eligible),
        qa_examples=len(all_qa),
    )
    encoder = E5Encoder.from_cache(
        Path(cache_dir).expanduser().resolve(),
        input_policy=policy,
        device=device,
        batch_size=batch_size,
        cpu_threads=cpu_threads,
    )
    expected = e5_specification(policy)
    if encoder.specification != expected:
        raise ValueError("Semantic encoder must use the pinned E5 model and no-title input policy")
    prepared_queries = [encoder.builder.render_query(item.text) for item in phrases]
    query_vectors = encoder.encode_prepared(prepared_queries)
    validate_encoder_output(query_vectors, specification=expected, expected_rows=len(phrases))
    source_records = [
        (
            {
                **row,
                "retained_train_dev_qa": source_counts[key],
                "source_provenance": traces.get(key),
                "lexical_triage": source_triage.get(key),
            },
            row["text"],
        )
        for key, row in sorted(eligible.items())
    ]
    source_scores = _score(
        source_records,
        encoder,
        query_vectors,
        phrases,
        settings,
        batch_size,
        "semantic_passages_scored",
    )
    qa_records = []
    for identifier, row in sorted(all_qa.items()):
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        qa_records.append(
            (
                {
                    **row,
                    "title": eligible[row["source_ids"][0]]["title"],
                    "retained_in_current_train_dev": identifier in retained,
                    "lexical_triage": qa_triage.get(identifier),
                    "question_char_range": [
                        len("Question: "),
                        len("Question: ") + len(row["question"]),
                    ],
                    "answer_char_range": [len(text) - len(row["answer"]), len(text)],
                },
                text,
            )
        )
    qa_scores = _score(
        qa_records, encoder, query_vectors, phrases, settings, batch_size, "semantic_qa_scored"
    )
    calibration = _calibration(reviews, source_scores, qa_scores, qa_triage, settings["thresholds"])
    queries = [
        {
            **phrase.model_dump(mode="json"),
            "rendered_input": prepared.text,
            "token_count": prepared.token_count,
            "input_ids_sha256": fingerprint(list(prepared.input_ids)),
        }
        for phrase, prepared in zip(phrases, prepared_queries, strict=True)
    ]
    vectors_buffer = io.BytesIO()
    np.save(vectors_buffer, query_vectors, allow_pickle=False)
    payloads = {
        "queries.json": canonical(queries),
        "query-bank.csv": query_bytes,
        "query-vectors.npy": vectors_buffer.getvalue(),
        "passages.jsonl": b"".join(canonical(row) for row in source_scores),
        "qas.jsonl": b"".join(canonical(row) for row in qa_scores),
        "calibration.json": canonical(calibration),
        "review-evidence.json": canonical(reviews),
    }
    specification = {
        "version": VERSION,
        "bank_identity": manifest["identity"],
        "inputs": inputs,
        "query_bank_sha256": _digest(query_bytes),
        "settings": settings,
        "input_policy": policy.model_dump(mode="json"),
        "embedding_specification": expected.model_dump(mode="json"),
        "model_cache_manifest": encoder.model_manifest.model_dump(mode="json"),
        "execution": encoder.execution_report(),
        "lexical_audit": lexical_ref,
        "review_evidence_sha256": _digest(payloads["review-evidence.json"]),
        "score_artifact_hashes": {name: _digest(data) for name, data in payloads.items()},
        "scoring": {
            "query_count": 40,
            "title_in_embedding": False,
            "qa_template": "Question: {question}\\nAnswer: {answer}",
            "window_policy": "complete-disjoint-unicode-token-offsets.v1",
            "window_overlap_characters": 0,
            "truncation": "none; over-bound inputs fail",
            "aggregation": "maximum cosine per independent query over all windows",
            "query_score_order": [phrase.phrase_id for phrase in phrases],
            "limitation": "A high maximum may reflect only one window; inspect per-window scores. "
            "Longer inputs have more opportunities to match. Similarity does not "
            "establish factual correctness, support, pedagogy, or policy suitability.",
        },
    }
    identity = fingerprint(specification)
    destination = Path(output or root / "semantic-audits" / identity).expanduser().resolve()
    report = {
        "operation": "audit-qa-semantic-relevance",
        **specification,
        "identity": identity,
        "output": str(destination),
        "scope": SCOPE,
        "calibration_note": CALIBRATION_NOTE,
        "bank_filtering_applied": False,
        "threshold_selected": None,
        "counts": {
            "prepared_passages_total": len(passages),
            "audited_train_dev_passages": len(source_scores),
            "heldout_test_passages_excluded": len(passages) - len(source_scores),
            "retained_train_dev_qa_scored": len(retained),
            "historical_review_only_qa_scored": len(all_qa) - len(retained),
            "qa_examples_scored": len(qa_scores),
            "test_questions_read": 0,
            "source_windows": sum(len(row["windows"]) for row in source_scores),
            "qa_windows": sum(len(row["windows"]) for row in qa_scores),
            "inputs_truncated": 0,
            "review_packets": len(reviews),
            "reviewed_qa_ids": len({row["qa_id"] for row in calibration["qa_judgments"]}),
        },
        "threshold_size_effects": _coverage_grid(source_scores, qa_scores, settings["thresholds"]),
        "calibration": str(destination / "calibration.json"),
        "next_step": "Inspect agreement with existing human judgments and score distributions. "
        "Any filtering policy requires a separate explicit bank revision and qualification.",
    }
    payloads["audit.json"] = canonical(report)
    fields = (
        "qa_id",
        "qa_split",
        "source_partition",
        "document_id",
        "title",
        "retained_in_current_train_dev",
        "max_score",
        "question",
        "answer",
    )
    payloads["qa-scores.csv"] = _csv(qa_scores, fields)
    payloads["passage-scores.csv"] = _csv(
        source_scores,
        (
            "passage_id",
            "source_partition",
            "document_id",
            "title",
            "retained_train_dev_qa",
            "max_score",
        ),
    )
    payloads["manifest.json"] = canonical(
        {
            "operation": report["operation"],
            "identity": identity,
            "files": {name: _digest(data) for name, data in payloads.items()},
        }
    )
    if any(path.read_bytes() != data for path, data in snapshots.items()):
        raise ValueError("Frozen input changed while preparing the semantic audit")
    _publish_import(destination, payloads)
    _progress(
        "semantic_audit_completed",
        passages=len(source_scores),
        qa_examples=len(qa_scores),
        output=str(destination),
    )
    return report
