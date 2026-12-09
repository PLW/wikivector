"""Review every smoke-test outcome without another teacher call or silent QA filtering."""

from __future__ import annotations

import csv
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from experiments.lecture_qa import generate, generation_review
from experiments.lecture_qa.common import read_json
from tests.unit.test_lecture_qa_generate import prepared, provider_response, raw_qa


def generation(tmp_path, monkeypatch, *, count=5, modes=None, proposals=None):
    config, passages = prepared(tmp_path, count=count)
    config["teacher"].update(
        examples_per_passage=3, max_requests_per_run=5, api_key_env=None, max_retries=0
    )
    if count == 5:
        config["smoke_test"] = {
            "expected_passages": 5,
            "distinct_documents": True,
            "max_examples_per_passage": 3,
            "single_submission_per_passage": True,
        }
    by_text = {row["text"]: row for row in passages}
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        calls.append((method, address))
        if method == "GET":
            raise RuntimeError("simulated interruption while polling saved response")
        source = json.loads(body["input"][1]["content"])["source_passage"]
        passage = by_text[source]
        mode = (modes or {}).get(passage["passage_id"], "completed")
        if mode == "ambiguous":
            raise RuntimeError("simulated lost POST acknowledgement")
        examples = (
            proposals(passage)
            if proposals
            else [raw_qa(passage, "train", label=passage["passage_id"])]
        )
        response = provider_response(
            [] if mode == "zero" else examples,
            response_id="resp_" + passage["passage_id"].replace("-", "_"),
            status="queued" if mode == "pending" else "completed",
        )
        response["usage"] = {
            "input_tokens": 20,
            "output_tokens": 50,
            "total_tokens": 70,
            "output_tokens_details": {"reasoning_tokens": 30},
        }
        if mode == "malformed":
            response["output"][0]["content"][0]["text"] = "not a JSON response"
        return response

    monkeypatch.setattr(generate, "_http_json", http)
    report = generate.generate_bank(config)
    return config, passages, report, calls


def packet(config, report, **kwargs):
    result = generation_review.build_review(config, Path(report["output"]), **kwargs)
    return result, read_json(Path(result["output"]) / "packet.json")


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def replace_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_all(result):
    source_fields, sources = csv_rows(result["source_csv"])
    for row in sources:
        row.update(suitability="suitable", zero_output_judgment="not_applicable", notes="Reviewed")
    replace_csv(result["source_csv"], source_fields, sources)
    qa_fields, rows = csv_rows(result["qa_csv"])
    for row in rows:
        row.update(
            correctness_0_2="2",
            support_0_2="2",
            clarity_0_2="2",
            usefulness_0_2="1",
            source_issue="no",
            question_leakage="no",
            semantic_duplicate="no",
            duplicate_of="",
            disposition="accept",
            notes="Supported by the source; useful explanation.",
        )
    replace_csv(result["qa_csv"], qa_fields, rows)
    return qa_fields, rows


def summarize(result, output):
    return generation_review.summarize_review(
        Path(result["output"]),
        source_csv=Path(result["source_csv"]),
        qa_csv=Path(result["qa_csv"]),
        output=output,
    )


def test_complete_generation_packet_binds_five_sources_without_network(tmp_path, monkeypatch):
    config, passages, generated, calls = generation(tmp_path, monkeypatch)
    assert generated["complete"] and len(calls) == 5
    monkeypatch.setattr(
        generate, "_http_json", lambda *a, **kw: pytest.fail("Review called the teacher")
    )
    result, data = packet(config, generated)
    assert result["counts"]["sources_total"] == 5
    assert result["counts"]["proposals_total"] == 5
    assert result["counts"]["automatic_valid"] == 5
    assert {row["source_id"] for row in data["sources"]} == {row["passage_id"] for row in passages}
    assert all(row["status"] == "completed" for row in data["sources"])
    assert all(row["proposal_count"] == 1 for row in data["sources"])
    assert len({row["proposal_id"] for row in data["proposals"]}) == 5
    index = Path(result["index"]).read_text()
    assert all(row["text"] in index for row in passages)
    assert all(row["title"] in index for row in passages)


def test_zero_pending_malformed_and_ambiguous_are_not_collapsed_to_empty_qa(tmp_path, monkeypatch):
    modes = {
        "passage-0": "zero",
        "passage-1": "pending",
        "passage-2": "malformed",
        "passage-3": "ambiguous",
    }
    config, _, generated, _ = generation(tmp_path, monkeypatch, modes=modes)
    assert generated["errors"]
    result, data = packet(config, generated)
    sources = {row["source_id"]: row for row in data["sources"]}
    assert sources["passage-0"]["status"] == "zero_output"
    assert sources["passage-0"]["proposal_count"] == 0
    assert sources["passage-1"]["status"] == "pending"
    assert sources["passage-2"]["status"] == "invalid"
    assert sources["passage-3"]["status"] == "ambiguous"
    assert sources["passage-4"]["status"] == "completed"
    assert all(sources[f"passage-{i}"]["proposal_count"] is None for i in (1, 2, 3))
    assert result["counts"]["sources_total"] == 5
    assert result["counts"]["proposals_total"] == 1
    assert "not a JSON response" in Path(result["index"]).read_text()
    summary = summarize(result, tmp_path / "pending-summary.json")
    assert summary["counts"]["sources_pending_review"] == 5
    assert summary["counts"]["proposals_pending_review"] == 1
    assert summary["counts"]["accepted"] == 0


def test_usage_counts_latest_responses_once_and_retains_incomplete_usage(tmp_path, monkeypatch):
    config, _, generated, _ = generation(
        tmp_path,
        monkeypatch,
        modes={
            "passage-0": "zero",
            "passage-1": "pending",
            "passage-2": "malformed",
            "passage-3": "ambiguous",
        },
    )
    result, data = packet(config, generated)
    usage = data["usage"]
    assert usage["sources_with_usage"] == 4
    assert usage["sources_without_usage"] == 1
    assert usage["unique_responses_with_usage"] == 4
    assert usage["fieldwise_totals"] == {
        "input_tokens": 80,
        "output_tokens": 200,
        "total_tokens": 280,
        "output_tokens_details.reasoning_tokens": 120,
    }
    assert result["usage"] == usage
    assert summarize(result, tmp_path / "usage-summary.json")["usage"] == usage


def test_all_zero_responses_need_source_judgments_and_keep_zero_qa_denominator(
    tmp_path, monkeypatch
):
    config, _, generated, _ = generation(
        tmp_path, monkeypatch, modes={f"passage-{i}": "zero" for i in range(5)}
    )
    result, data = packet(config, generated)
    assert data["counts"]["source_status_counts"] == {"zero_output": 5}
    assert not data["proposals"]
    fields, rows = csv_rows(result["source_csv"])
    for row in rows:
        row["suitability"] = "unusable"
    replace_csv(result["source_csv"], fields, rows)
    pending = summarize(result, tmp_path / "pending-zero-summary.json")
    assert pending["counts"]["sources_pending_review"] == 5
    for row in rows:
        row.update(zero_output_judgment="appropriate", notes="No self-contained question supported")
    replace_csv(result["source_csv"], fields, rows)
    summary = summarize(result, tmp_path / "zero-summary.json")
    assert summary["counts"]["sources_reviewed"] == 5
    assert summary["counts"]["sources_pending_review"] == 0
    assert summary["counts"]["proposals_total"] == 0
    assert summary["counts"]["proposals_pending_review"] == 0
    assert summary["counts"]["accepted"] == 0
    assert summary["accepted_proposal_ids"] == []


def test_observable_invalid_duplicate_and_excess_proposals_are_all_retained(tmp_path, monkeypatch):
    def proposals(passage):
        valid = raw_qa(passage, "train", label="shared")
        return [
            valid,
            dict(valid),
            {
                **valid,
                "question": "Which claim is unsupported?",
                "evidence_quotes": ["absent quote"],
            },
            "malformed proposal item",
        ]

    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1, proposals=proposals)
    assert generated["errors"] and generated["completed_passages"] == 0
    result, data = packet(config, generated)
    assert result["counts"]["proposals_total"] == 4
    assert len(data["proposals"]) == 4
    assert [item["ordinal"] for item in data["proposals"]] == [1, 2, 3, 4]
    assert data["proposals"][-1]["raw"] == "malformed proposal item"
    assert any("duplicate" in str(item["automatic_errors"]).lower() for item in data["proposals"])
    assert data["proposals"][2]["automatic_valid"] is False
    assert data["sources"][0]["status"] == "invalid"


def test_review_retains_questions_that_freezing_cannot_use_for_training(tmp_path, monkeypatch):
    config, _, generated, _ = generation(
        tmp_path,
        monkeypatch,
        count=1,
        proposals=lambda passage: [raw_qa(passage, "test")],
    )
    with pytest.raises(ValueError, match="No usable training QA"):
        generate.freeze_qa(config, generated["output"])
    result, data = packet(config, generated)
    assert result["counts"]["proposals_total"] == 1
    assert data["proposals"][0]["automatic_valid"] is True


class Tags(HTMLParser):
    def __init__(self, value):
        super().__init__()
        self.tags = []
        self.attributes = []
        self.scripts = []
        self.feed(value)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)
        if tag == "script":
            self.scripts.append(dict(attrs))


def test_html_escapes_generated_source_markup(tmp_path, monkeypatch):
    def proposals(passage):
        return [
            {
                **raw_qa(passage, "train"),
                "question": 'Explain <img src=x onerror="alert(1)"> and <script>bad()</script>.',
                "answer": "A literal <script> is source text, never a browser instruction.",
            }
        ]

    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1, proposals=proposals)
    result, _ = packet(config, generated)
    contents = Path(result["index"]).read_text()
    parsed = Tags(contents)
    assert "img" not in parsed.tags
    assert {script.get("id") for script in parsed.scripts} == {
        "review-packet",
        "review-app-script",
    }
    assert len(parsed.scripts) == 2
    assert all("src" not in script for script in parsed.scripts)
    assert (
        next(script for script in parsed.scripts if script["id"] == "review-packet")["type"]
        == "application/json"
    )
    assert all(not name.casefold().startswith("on") for name, _ in parsed.attributes)
    assert "&lt;script&gt;" in contents


def test_packet_reuse_preserves_human_csv_edits(tmp_path, monkeypatch):
    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1)
    result, _ = packet(config, generated)
    score_all(result)
    before = Path(result["qa_csv"]).read_bytes()
    repeated, _ = packet(config, generated)
    assert repeated["output"] == result["output"]
    assert Path(result["qa_csv"]).read_bytes() == before
    summary = summarize(repeated, tmp_path / "summary.json")
    assert summary["counts"]["accepted"] == 1


def test_summary_accepts_supported_examples_and_does_not_create_training_data(
    tmp_path, monkeypatch
):
    config, _, generated, _ = generation(tmp_path, monkeypatch)
    result, data = packet(config, generated)
    score_all(result)
    summary_path = tmp_path / "summary.json"
    summary = summarize(result, summary_path)
    assert summary["counts"]["sources_reviewed"] == 5
    assert summary["counts"]["proposals_reviewed"] == 5
    assert summary["counts"]["accepted"] == 5
    assert summary["counts"]["sources_pending_review"] == 0
    assert summary["counts"]["proposals_pending_review"] == 0
    assert set(summary["accepted_proposal_ids"]) == {
        row["proposal_id"] for row in data["proposals"]
    }
    assert read_json(summary_path) == summary
    assert not (Path(config["output_dir"]) / "qa-banks").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("correctness_0_2", "1"),
        ("support_0_2", "0"),
        ("clarity_0_2", "1"),
        ("usefulness_0_2", "0"),
        ("question_leakage", "yes"),
        ("semantic_duplicate", "yes"),
        ("source_issue", "yes"),
    ],
)
def test_accept_cannot_override_failed_rubric_dimension(tmp_path, monkeypatch, field, value):
    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1)
    result, _ = packet(config, generated)
    fields, rows = score_all(result)
    rows[0][field] = value
    replace_csv(result["qa_csv"], fields, rows)
    with pytest.raises(ValueError):
        summarize(result, tmp_path / "invalid-summary.json")
    assert not (tmp_path / "invalid-summary.json").exists()


@pytest.mark.parametrize("failure", ["automatic", "source"])
def test_automatic_rejection_or_unsuitable_source_blocks_accept(tmp_path, monkeypatch, failure):
    def proposals(passage):
        raw = raw_qa(passage, "train")
        if failure == "automatic":
            raw["evidence_quotes"] = ["This quotation is not present in the source."]
        return [raw]

    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1, proposals=proposals)
    result, _ = packet(config, generated)
    score_all(result)
    fields, rows = csv_rows(result["source_csv"])
    rows[0]["suitability"] = "needs_context" if failure == "source" else "suitable"
    replace_csv(result["source_csv"], fields, rows)
    with pytest.raises(ValueError):
        summarize(result, tmp_path / "invalid-summary.json")


def test_edit_reject_and_blank_dispositions_have_separate_denominators(tmp_path, monkeypatch):
    config, _, generated, _ = generation(tmp_path, monkeypatch, count=3)
    result, _ = packet(config, generated)
    fields, rows = score_all(result)
    rows[0].update(disposition="edit", notes="Revise ambiguous question")
    rows[1].update(disposition="reject", notes="Not useful for this lecture task")
    rows[2].update(disposition="", notes="Still reviewing")
    replace_csv(result["qa_csv"], fields, rows)
    summary = summarize(result, tmp_path / "summary.json")
    assert summary["counts"]["accepted"] == 0
    assert summary["counts"]["edit"] == summary["counts"]["rejected"] == 1
    assert summary["counts"]["proposals_total"] == 3
    assert summary["counts"]["proposals_reviewed"] == 2
    assert summary["counts"]["proposals_pending_review"] == 1


@pytest.mark.parametrize("change", ["unknown_id", "original_answer", "duplicate_row", "packet"])
def test_review_identity_or_original_content_tampering_fails(tmp_path, monkeypatch, change):
    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1)
    result, _ = packet(config, generated)
    fields, rows = score_all(result)
    if change == "unknown_id":
        rows[0]["proposal_id"] = "not-an-original-proposal"
    elif change == "original_answer":
        rows[0]["answer"] = "A substituted answer must be reviewed as a new artifact."
    elif change == "duplicate_row":
        rows.append(dict(rows[0]))
    else:
        path = Path(result["output"]) / "packet.json"
        data = read_json(path)
        data["proposals"][0]["answer"] = "changed after packet creation"
        path.write_text(json.dumps(data))
    replace_csv(result["qa_csv"], fields, rows)
    with pytest.raises(ValueError):
        summarize(result, tmp_path / "invalid-summary.json")


def test_changed_source_bytes_are_rejected_before_review(tmp_path, monkeypatch):
    config, _, generated, _ = generation(tmp_path, monkeypatch, count=1)
    corpus = Path(config["output_dir"]) / "corpus/corpus.jsonl"
    corpus.write_bytes(corpus.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Prepared corpus differs"):
        packet(config, generated)
