"""Browser review files round-trip into verified CSV judgments without changing data."""

from __future__ import annotations

import copy
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import generate, generation_review, review_import, review_ui
from experiments.lecture_qa.common import read_json
from tests.unit.test_lecture_qa_generate import raw_qa
from tests.unit.test_lecture_qa_generation_review import csv_rows, generation, packet


def review_packet(tmp_path, monkeypatch, **kwargs):
    config, _, generated, _ = generation(tmp_path, monkeypatch, **kwargs)
    result, data = packet(config, generated)
    monkeypatch.setattr(
        generate, "_http_json", lambda *a, **kw: pytest.fail("Browser review called the teacher")
    )
    return config, generated, result, data


def browser_judgments(data, *, accept=False):
    document = {
        "version": "lecture-qa-browser-review.v1",
        "packet_identity": data["identity"],
        "sources": [
            {
                "source_id": row["source_id"],
                **{field: "" for field in generation_review.SOURCE_EDITABLE},
            }
            for row in data["sources"]
        ],
        "qa": [
            {
                "proposal_id": row["proposal_id"],
                **{field: "" for field in generation_review.QA_EDITABLE},
            }
            for row in data["proposals"]
        ],
    }
    if accept:
        for source in document["sources"]:
            source.update(suitability="suitable", zero_output_judgment="not_applicable")
        for row in document["qa"]:
            row.update(
                correctness_0_2="2",
                support_0_2="2",
                clarity_0_2="2",
                usefulness_0_2="1",
                source_issue="no",
                question_leakage="no",
                semantic_duplicate="no",
                disposition="accept",
            )
    return document


def write_judgments(tmp_path, document):
    path = tmp_path / "browser-review.json"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def snapshot(directory):
    return {path: path.read_bytes() for path in Path(directory).rglob("*") if path.is_file()}


def assert_unchanged(before):
    assert all(path.read_bytes() == content for path, content in before.items())


def test_import_preserves_zero_scores_multiline_notes_and_all_review_dispositions(
    tmp_path, monkeypatch
):
    config, generated, packet_report, data = review_packet(tmp_path, monkeypatch, count=4)
    bank = generate.freeze_qa(config, generated["output"])
    before = snapshot(config["output_dir"])
    document = browser_judgments(data, accept=True)
    note = 'Needs context: "weights", β, and a literal </script>.\nSecond line stays here.'
    document["sources"][0]["notes"] = note
    document["qa"][0]["notes"] = note
    document["qa"][1].update(disposition="edit", notes="Clarify the hidden assumption.")
    document["qa"][2].update(disposition="reject", correctness_0_2="0", notes=note)
    document["qa"][3].update(disposition="", support_0_2="0", notes="Review is unfinished.")
    result = review_import.import_browser_review(
        Path(packet_report["output"]),
        write_judgments(tmp_path, document),
        output=tmp_path / "reviewed",
    )
    assessment = read_json(result["assessment"])
    assert assessment["counts"]["accepted"] == 1
    assert assessment["counts"]["edit"] == 1
    assert assessment["counts"]["rejected"] == 1
    assert assessment["counts"]["proposals_pending_review"] == 1
    assert result["counts"] == assessment["counts"]
    assert not result["review_complete"]
    assert result["packet_identity"] == data["identity"]
    source_fields, sources = csv_rows(result["source_csv"])
    qa_fields, rows = csv_rows(result["qa_csv"])
    assert source_fields == [*generation_review.SOURCE_FIXED, *generation_review.SOURCE_EDITABLE]
    assert qa_fields == [*generation_review.QA_FIXED, *generation_review.QA_EDITABLE]
    source_by_id = {row["source_id"]: row for row in sources}
    qa_by_id = {row["proposal_id"]: row for row in rows}
    for source in document["sources"]:
        assert all(
            source_by_id[source["source_id"]][field] == value for field, value in source.items()
        )
    for judgment in document["qa"]:
        row = qa_by_id[judgment["proposal_id"]]
        assert all(row[field] == value for field, value in judgment.items())
    assert qa_by_id[document["qa"][2]["proposal_id"]]["correctness_0_2"] == "0"
    assert qa_by_id[document["qa"][3]["proposal_id"]]["support_0_2"] == "0"
    assert read_json(Path(bank["output"]) / "manifest.json") == bank
    assert_unchanged(before)


def test_pending_browser_export_does_not_silently_approve_anything(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=2)
    result = review_import.import_browser_review(
        Path(packet_report["output"]), write_judgments(tmp_path, browser_judgments(data))
    )
    assert result["counts"]["accepted"] == 0
    assert result["counts"]["sources_pending_review"] == 2
    assert result["counts"]["proposals_pending_review"] == 2
    assert not result["review_complete"]
    _, rows = csv_rows(result["qa_csv"])
    assert all(row[field] == "" for row in rows for field in generation_review.QA_EDITABLE)
    assert not (tmp_path / "qa-banks").exists()


def test_csv_fixed_text_is_reconstructed_and_formula_escaped_from_verified_packet(
    tmp_path, monkeypatch
):
    question = '=SUM(1, 2) is literal notation.\nWhat does "α" represent?'

    def proposals(passage):
        return [{**raw_qa(passage, "train"), "question": question}]

    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1, proposals=proposals)
    result = review_import.import_browser_review(
        Path(packet_report["output"]),
        write_judgments(tmp_path, browser_judgments(data, accept=True)),
    )
    _, original = csv_rows(packet_report["qa_csv"])
    _, imported = csv_rows(result["qa_csv"])
    assert imported[0]["question"] == "'" + question
    for field in generation_review.QA_FIXED:
        assert imported[0][field] == original[0][field]
    assert result["review_complete"]


@pytest.mark.parametrize(
    "change",
    [
        "version",
        "packet_identity",
        "root_extra",
        "root_missing",
        "root_not_object",
        "source_missing",
        "source_duplicate",
        "source_unknown",
        "source_field_missing",
        "source_fixed_text_injection",
        "qa_missing",
        "qa_duplicate",
        "qa_unknown",
        "qa_field_missing",
        "qa_fixed_text_injection",
        "qa_not_array",
        "score_number",
        "notes_not_string",
    ],
)
def test_invalid_browser_export_never_publishes_csvs(tmp_path, monkeypatch, change):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=2)
    document = browser_judgments(data, accept=True)
    if change == "version":
        document["version"] = "lecture-qa-browser-review.v99"
    elif change == "packet_identity":
        document["packet_identity"] = "0" * 64
    elif change == "root_extra":
        document["authoritative_answer"] = "Substituted content"
    elif change == "root_missing":
        del document["version"]
    elif change == "root_not_object":
        document = []
    elif change == "source_missing":
        document["sources"].pop()
    elif change == "source_duplicate":
        document["sources"].append(copy.deepcopy(document["sources"][0]))
    elif change == "source_unknown":
        document["sources"][0]["source_id"] = "unknown-source"
    elif change == "source_field_missing":
        del document["sources"][0]["notes"]
    elif change == "source_fixed_text_injection":
        document["sources"][0]["title"] = "Changed title"
    elif change == "qa_missing":
        document["qa"].pop()
    elif change == "qa_duplicate":
        document["qa"].append(copy.deepcopy(document["qa"][0]))
    elif change == "qa_unknown":
        document["qa"][0]["proposal_id"] = "unknown-proposal"
    elif change == "qa_field_missing":
        del document["qa"][0]["disposition"]
    elif change == "qa_fixed_text_injection":
        document["qa"][0]["answer"] = "Changed answer"
    elif change == "qa_not_array":
        document["qa"] = {}
    elif change == "score_number":
        document["qa"][0]["correctness_0_2"] = 0
    else:
        document["qa"][0]["notes"] = ["not", "a", "string"]
    before = snapshot(packet_report["output"])
    output = tmp_path / "invalid-import"
    with pytest.raises(ValueError):
        review_import.import_browser_review(
            Path(packet_report["output"]), write_judgments(tmp_path, document), output=output
        )
    assert not output.exists()
    assert_unchanged(before)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("correctness_0_2", "1"),
        ("support_0_2", "3"),
        ("clarity_0_2", ""),
        ("usefulness_0_2", "0"),
        ("source_issue", ""),
        ("question_leakage", "yes"),
        ("semantic_duplicate", "sometimes"),
        ("disposition", "approved"),
        ("duplicate_of", "unknown-proposal"),
    ],
)
def test_browser_import_cannot_override_existing_acceptance_gates(
    tmp_path, monkeypatch, field, value
):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    document = browser_judgments(data, accept=True)
    document["qa"][0][field] = value
    with pytest.raises(ValueError):
        review_import.import_browser_review(
            Path(packet_report["output"]),
            write_judgments(tmp_path, document),
            output=tmp_path / "invalid-import",
        )
    assert not (tmp_path / "invalid-import").exists()


@pytest.mark.parametrize("disposition", ["edit", "reject"])
def test_edit_and_reject_require_notes_before_publishing(tmp_path, monkeypatch, disposition):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    document = browser_judgments(data, accept=True)
    document["qa"][0]["disposition"] = disposition
    with pytest.raises(ValueError, match="notes"):
        review_import.import_browser_review(
            Path(packet_report["output"]),
            write_judgments(tmp_path, document),
            output=tmp_path / "invalid-import",
        )
    assert not (tmp_path / "invalid-import").exists()


@pytest.mark.parametrize("suitability", ["needs_context", "unknown"])
def test_source_judgments_are_validated_for_accepted_examples(tmp_path, monkeypatch, suitability):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    document = browser_judgments(data, accept=True)
    document["sources"][0]["suitability"] = suitability
    with pytest.raises(ValueError):
        review_import.import_browser_review(
            Path(packet_report["output"]), write_judgments(tmp_path, document)
        )


def test_browser_accept_cannot_bypass_an_automatic_rejection(tmp_path, monkeypatch):
    def proposals(passage):
        return [{**raw_qa(passage, "train"), "evidence_quotes": ["This quote is absent."]}]

    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1, proposals=proposals)
    assert not data["proposals"][0]["automatic_valid"]
    with pytest.raises(ValueError, match="Acceptance gates"):
        review_import.import_browser_review(
            Path(packet_report["output"]),
            write_judgments(tmp_path, browser_judgments(data, accept=True)),
            output=tmp_path / "invalid-import",
        )
    assert not (tmp_path / "invalid-import").exists()


def test_zero_output_judgments_can_complete_a_review_without_inventing_qa(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(
        tmp_path, monkeypatch, count=1, modes={"passage-0": "zero"}
    )
    document = browser_judgments(data)
    document["sources"][0].update(
        suitability="unusable", zero_output_judgment="appropriate", notes="No useful evidence."
    )
    result = review_import.import_browser_review(
        Path(packet_report["output"]), write_judgments(tmp_path, document)
    )
    assert result["review_complete"]
    assert result["counts"]["sources_reviewed"] == 1
    assert result["counts"]["proposals_total"] == result["counts"]["accepted"] == 0
    assert csv_rows(result["qa_csv"])[1] == []


def test_import_reuses_identical_publication_but_preserves_existing_edits(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    document = browser_judgments(data, accept=True)
    judgments_path = write_judgments(tmp_path, document)
    output = tmp_path / "reviewed"
    first = review_import.import_browser_review(
        Path(packet_report["output"]), judgments_path, output=output
    )
    second = review_import.import_browser_review(
        Path(packet_report["output"]), judgments_path, output=output
    )
    assert first == second
    csv_path = Path(first["qa_csv"])
    csv_path.write_bytes(csv_path.read_bytes() + b"\n")
    before = snapshot(output)
    with pytest.raises(ValueError):
        review_import.import_browser_review(
            Path(packet_report["output"]), judgments_path, output=output
        )
    assert_unchanged(before)


def test_changed_draft_needs_a_new_import_output_directory(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    document = browser_judgments(data)
    output = tmp_path / "reviewed"
    review_import.import_browser_review(
        Path(packet_report["output"]), write_judgments(tmp_path, document), output=output
    )
    before = snapshot(output)
    document["qa"][0]["notes"] = "A later revision"
    with pytest.raises(ValueError):
        review_import.import_browser_review(
            Path(packet_report["output"]), write_judgments(tmp_path, document), output=output
        )
    assert_unchanged(before)
    changed = review_import.import_browser_review(
        Path(packet_report["output"]),
        write_judgments(tmp_path, document),
        output=tmp_path / "reviewed-v2",
    )
    assert csv_rows(changed["qa_csv"])[1][0]["notes"] == "A later revision"


def test_reordered_export_has_the_same_import_identity(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=2)
    document = browser_judgments(data, accept=True)
    first = review_import.import_browser_review(
        Path(packet_report["output"]), write_judgments(tmp_path, document)
    )
    document["sources"].reverse()
    document["qa"].reverse()
    second = review_import.import_browser_review(
        Path(packet_report["output"]), write_judgments(tmp_path, document)
    )
    assert first == second


def test_cli_renders_and_imports_without_a_teacher_configuration(tmp_path, monkeypatch, capsys):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    capsys.readouterr()
    assert cli.main(["review-ui", "--packet-dir", packet_report["output"]]) == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["packet_identity"] == data["identity"]
    assert Path(rendered["index"]).is_file()
    output = tmp_path / "reviewed"
    output.mkdir()
    assert (
        cli.main(
            [
                "review-import",
                "--packet-dir",
                packet_report["output"],
                "--judgments",
                str(write_judgments(tmp_path, browser_judgments(data, accept=True))),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    imported = json.loads(capsys.readouterr().out)
    assert imported["counts"]["accepted"] == 1
    assert imported["review_complete"]
    assert Path(imported["source_csv"]).parent == output
    assert Path(imported["qa_csv"]).parent == output


def test_corrupt_packet_is_rejected_before_import_or_render(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    packet_dir = Path(packet_report["output"])
    judgments_path = write_judgments(tmp_path, browser_judgments(data))
    packet_path = packet_dir / "packet.json"
    packet_path.write_bytes(packet_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="artifact"):
        review_import.import_browser_review(packet_dir, judgments_path)
    with pytest.raises(ValueError, match="artifact"):
        review_import.render_review_ui(packet_dir)
    assert not (packet_dir / "review.html").exists()


def test_render_existing_packet_preserves_immutable_artifacts_and_csv_edits(tmp_path, monkeypatch):
    _, _, packet_report, data = review_packet(tmp_path, monkeypatch, count=1)
    packet_dir = Path(packet_report["output"])
    csv_path = Path(packet_report["qa_csv"])
    csv_path.write_bytes(csv_path.read_bytes() + b"\n")
    before = snapshot(packet_dir)
    result = review_import.render_review_ui(packet_dir)
    assert Path(result["index"]) == packet_dir / "review.html"
    assert result["packet_identity"] == data["identity"]
    assert_unchanged(before)
    assert review_import.render_review_ui(packet_dir) == result
    assert_unchanged(before)


@pytest.mark.parametrize(
    "filename", ["index.html", "packet.json", "manifest.json", "qa.csv", "sources.csv"]
)
def test_render_cannot_replace_protected_packet_files(tmp_path, monkeypatch, filename):
    _, _, packet_report, _ = review_packet(tmp_path, monkeypatch, count=1)
    packet_dir = Path(packet_report["output"])
    before = snapshot(packet_dir)
    with pytest.raises(ValueError):
        review_import.render_review_ui(packet_dir, output=packet_dir / filename)
    assert_unchanged(before)


def test_render_refuses_unrelated_file_at_requested_output(tmp_path, monkeypatch):
    _, _, packet_report, _ = review_packet(tmp_path, monkeypatch, count=1)
    output = tmp_path / "someone-elses-review.html"
    output.write_text("Keep this document.", encoding="utf-8")
    with pytest.raises(ValueError):
        review_import.render_review_ui(Path(packet_report["output"]), output=output)
    assert output.read_text() == "Keep this document."


class Scripts(HTMLParser):
    def __init__(self, contents):
        super().__init__()
        self.tags = []
        self.attributes = []
        self.scripts = {}
        self.active_script = None
        self.feed(contents)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)
        if tag == "script":
            self.active_script = dict(attrs).get("id")
            assert self.active_script not in self.scripts
            self.scripts[self.active_script] = {"attributes": dict(attrs), "text": ""}

    def handle_data(self, data):
        if self.active_script is not None:
            self.scripts[self.active_script]["text"] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.active_script = None


def test_embedded_packet_cannot_break_out_of_script_or_inject_markup(tmp_path, monkeypatch):
    _, _, _, data = review_packet(tmp_path, monkeypatch, count=1)
    malicious = '</script><img src=x onerror="alert(1)"><script>alert(2)</script>&\u2028\u2029'
    data["sources"][0]["text"] = malicious
    data["sources"][0]["title"] = malicious
    data["sources"][0]["source_url"] = "javascript:alert(3)"
    data["proposals"][0]["question"] = malicious
    data["proposals"][0]["answer"] = malicious
    contents = review_ui.render_review_html(data)
    parsed = Scripts(contents)
    assert set(parsed.scripts) == {"review-packet", "review-app-script"}
    assert "img" not in parsed.tags
    assert all(not name.casefold().startswith("on") for name, _ in parsed.attributes)
    assert all("src" not in script["attributes"] for script in parsed.scripts.values())
    assert not any(
        name == "href" and value.startswith("javascript:") for name, value in parsed.attributes
    )
    embedded = parsed.scripts["review-packet"]
    assert embedded["attributes"]["type"] == "application/json"
    assert json.loads(embedded["text"]) == data
    assert all(value not in embedded["text"] for value in ("<", ">", "&", "\u2028", "\u2029"))
    assert "&lt;/script&gt;" in contents
