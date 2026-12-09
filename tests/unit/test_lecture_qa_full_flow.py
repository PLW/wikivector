"""Full-build freezing and the review command share one auditable QA bank."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import bank_quality, build, generate
from experiments.lecture_qa.common import (
    file_sha256,
    fingerprint,
    read_json,
    read_jsonl,
    write_json,
)
from tests.unit.test_lecture_qa_generate import prepared, provider_response, raw_qa


def test_full_build_freezes_quality_and_reviews_only_development_examples(
    tmp_path, monkeypatch, capsys
):
    fixture_config, passages = prepared(tmp_path, count=50, fractions=(0.8, 0.1, 0.1))
    template = Path(__file__).parents[2] / "configs/lecture-qa-full-v1.json"
    config = read_json(template)
    config.update(output_dir=fixture_config["output_dir"], qa=fixture_config["qa"])
    config["teacher"].update(model="test-teacher", api_key_env=None, concurrency=1)
    config["pricing"]["model"] = "test-teacher"
    primary, secondary = [row for row in passages if row["source_partition"] == "train"][:2]
    heldout_dev = next(row for row in passages if row["source_partition"] == "dev")
    heldout_test = next(row for row in passages if row["source_partition"] == "test")
    secret = "SECRET_TEST_REFERENCE"
    long_answer = {
        **raw_qa(secondary, "train", label="overlong answer"),
        "answer": " ".join(["word"] * 151),
    }
    payloads = {
        primary["title"]: [
            raw_qa(primary, "train", label="training explanation"),
            raw_qa(primary, "dev", label="known-source development"),
            raw_qa(primary, "test", label=f"{secret} known source"),
        ],
        secondary["title"]: [
            {
                **raw_qa(secondary, "train", label="training definition"),
                "category": "definition",
            },
            long_answer,
        ],
        heldout_dev["title"]: [
            {
                **raw_qa(heldout_dev, "dev", label="held-out development"),
                "category": "comparison",
            }
        ],
        heldout_test["title"]: [
            {
                **raw_qa(heldout_test, "test", label=f"{secret} held-out article"),
                "category": "application",
            }
        ],
    }
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        title = json.loads(body["input"][1]["content"])["title"]
        calls.append(title)
        return provider_response(payloads.get(title, []), response_id=f"resp_{len(calls)}")

    monkeypatch.setattr(generate, "_http_json", http)
    generated = build.build_qa(config)
    assert generated["complete"] and not generated["errors"]
    assert len(calls) == len(set(calls)) == len(passages)
    monkeypatch.setattr(
        generate, "_http_json", lambda *a, **kw: pytest.fail("Offline step made HTTP")
    )

    bank = generate.freeze_qa(config, generated["output"])
    bank_dir = Path(bank["output"])
    rows = read_jsonl(bank_dir / "all.jsonl")
    assert bank["splits"] == {"train": 2, "dev": 2, "test": 2}
    assert Counter(row["category"] for row in rows) == {
        "explanation": 3,
        "definition": 1,
        "comparison": 1,
        "application": 1,
    }
    assert all(row["messages"][-1]["content"] == row["answer"] for row in rows)
    rejected = read_jsonl(bank_dir / "rejected.jsonl")
    assert len(rejected) == bank["rejected_examples"] == 1
    assert rejected[0]["passage_id"] == secondary["passage_id"]
    assert "word limit" in rejected[0]["reason"]
    policy = bank_quality.quality_policy(config)
    assert bank["bank_quality"] == policy
    assert bank["quality_report"] == {
        "path": "quality.json",
        "sha256": file_sha256(bank_dir / "quality.json"),
    }
    quality = read_json(bank_dir / "quality.json")
    assert quality["retained_examples"] == 6
    assert quality["rejection_reasons"] == {rejected[0]["reason"]: 1}
    assert quality["teacher_category_counts"] == dict(Counter(row["category"] for row in rows))
    assert quality["training_articles_disjoint_from_heldout_articles"] is True
    assert quality["human_reviewed"] is False
    assert quality["answer_words"]["maximum"] <= 150

    test_rows = [row for row in rows if row["qa_split"] == "test"]
    assert {row["eval_track"] for row in test_rows} == {"known_source", "heldout_article"}
    config_path = tmp_path / "full-config.json"
    write_json(config_path, config)
    original_read = bank_quality.read_jsonl

    def no_test_answers(path):
        assert Path(path).name != "test.jsonl", "Development review opened test answers"
        return original_read(path)

    monkeypatch.setattr(bank_quality, "read_jsonl", no_test_answers)
    assert cli.main(["data-review", "--config", str(config_path), "--qa-bank", str(bank_dir)]) == 0
    review = json.loads(capsys.readouterr().out)
    packet = read_json(Path(review["output"]) / "packet.json")
    assert packet["generation_complete"] is True
    assert packet["bank_identity"] == bank["identity"]
    assert review["counts"]["selected_splits"] == {"train": 2, "dev": 2}
    assert {item["proposal_id"] for item in packet["proposals"]} == {
        row["qa_id"] for row in rows if row["qa_split"] in {"train", "dev"}
    }
    assert heldout_test["document_id"] not in {row["document_id"] for row in packet["sources"]}
    for name in ("packet.json", "index.html", "qa.csv"):
        assert secret not in (Path(review["output"]) / name).read_text()

    # Opting out must retain the legacy bank identity and record schema.
    legacy_config = {key: value for key, value in config.items() if key != "bank_quality"}
    legacy = generate.freeze_qa(legacy_config, generated["output"])
    references = [
        {"path": path.name, "sha256": file_sha256(path)}
        for path in sorted((Path(generated["output"]) / "responses").glob("*.json"))
    ]
    legacy_specification = {
        "generation": generated["generation_identity"],
        "responses": references,
        "qa": config["qa"],
    }
    assert legacy["identity"] == fingerprint(legacy_specification)
    assert bank["identity"] == fingerprint({**legacy_specification, "bank_quality": policy})
    assert "quality_report" not in legacy and "bank_quality" not in legacy
    assert legacy["rows"] == 7 and legacy["rejected_examples"] == 0
    assert all("category" not in row for row in read_jsonl(Path(legacy["output"]) / "all.jsonl"))
    assert generate.freeze_qa(config, generated["output"]) == bank
