"""Select a fixed, bounded held-out development panel before generation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from . import train
from .common import file_sha256, fingerprint, read_json

VERSION = "lecture-qa-generation-panel.v1"


def _policy(path: str | Path) -> tuple[dict[str, Any], list[tuple[str, re.Pattern[str]]]]:
    policy = read_json(path)
    if not isinstance(policy, dict) or policy.get("version") != VERSION:
        raise ValueError("Unsupported generation-panel policy")
    for key in ("max_examples", "max_reference_tokens"):
        train._positive_int(policy.get(key), key)
    if not isinstance(policy.get("seed"), str) or not policy["seed"].strip():
        raise ValueError("Generation-panel seed must be nonempty text")
    control = policy.get("negative_control", {})
    if not isinstance(control, dict) or not all(
        isinstance(control.get(key), str) and control[key].strip() for key in ("qa_id", "reason")
    ):
        raise ValueError("Policy must identify and explain the inspected negative control")
    groups = policy.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Generation-panel policy requires topical groups")
    compiled = []
    for group in groups:
        if not isinstance(group, dict) or not re.fullmatch(
            r"[a-z][a-z0-9_-]*", str(group.get("id", ""))
        ):
            raise ValueError("Topical group IDs must be lowercase identifiers")
        pattern = group.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Every topical group requires a regex pattern")
        compiled.append((group["id"], re.compile(pattern, re.IGNORECASE)))
    if len({name for name, _ in compiled}) != len(compiled):
        raise ValueError("Topical group IDs must be unique")
    return policy, compiled


def select_dev_panel(
    runtime: train.Runtime,
    reload_report: dict[str, Any],
    policy_path: str | Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Return rows and selection metadata only; never load a model or generate text."""
    train._positive_int(max_new_tokens, "max_new_tokens")
    policy_path = Path(policy_path).expanduser().resolve()
    policy, groups = _policy(policy_path)
    config, tokenizer = runtime.config, runtime.tokenizer
    training = train.read_rows(config["data"]["train_jsonl"])
    validation = train.read_rows(config["data"]["validation_jsonl"])
    train.validate_split(training, validation)
    control_id = policy["negative_control"]["qa_id"]
    if reload_report.get("id") != control_id:
        raise ValueError("Saved reload ID differs from the policy's inspected negative control")
    controls = [row for row in validation if row["id"] == control_id]
    if len(controls) != 1:
        raise ValueError("Negative control must uniquely identify a validation row")
    control = controls[0]

    def prompt_tokens(row: dict[str, Any]) -> int:
        prefix = train.generation_prefix(tokenizer, row["messages"][:-1], config)
        return len(tokenizer.encode(prefix, add_special_tokens=False))

    limit = config["loader"]["max_seq_length"]
    if prompt_tokens(control) + max_new_tokens > limit:
        raise ValueError("Negative-control prompt does not fit the requested answer budget")
    reference_limit = min(policy["max_reference_tokens"], max_new_tokens - 1)
    counts: Counter[str] = Counter(validation_rows=len(validation))
    eligible: list[dict[str, Any]] = []
    for row in validation:
        if row["document_id"] == control["document_id"]:
            counts["control_article_excluded"] += 1
            continue
        text = (
            row.get("question", row["messages"][1]["content"])
            + "\n"
            + row["messages"][-1]["content"]
        )
        matches = [name for name, pattern in groups if pattern.search(text)]
        if not matches:
            counts["no_core_topic_evidence"] += 1
            continue
        encoded = train.encode_example(tokenizer, row, config)
        if encoded["answer_tokens"] > reference_limit:
            counts["reference_too_long"] += 1
            continue
        if prompt_tokens(row) + max_new_tokens > limit:
            counts["prompt_too_long"] += 1
            continue
        eligible.append(
            {
                "row": row,
                "groups": matches,
                "reference_tokens": encoded["answer_tokens"],
                "seeded_qa_hash": fingerprint({"seed": policy["seed"], "qa_id": row["id"]}),
            }
        )
    eligible.sort(key=lambda item: (item["seeded_qa_hash"], item["row"]["id"]))
    counts["eligible_qa_rows"] = len(eligible)
    counts["eligible_articles"] = len({item["row"]["document_id"] for item in eligible})
    eligible_by_group = {
        name: sum(name in item["groups"] for item in eligible) for name, _ in groups
    }
    selected: list[dict[str, Any]] = []
    documents: set[str] = set()
    while len(selected) < policy["max_examples"]:
        changed = False
        for name, _ in groups:
            item = next(
                (
                    item
                    for item in eligible
                    if name in item["groups"] and item["row"]["document_id"] not in documents
                ),
                None,
            )
            if item is None:
                continue
            documents.add(item["row"]["document_id"])
            selected.append(
                {
                    "row": item["row"],
                    "name": f"dev_{len(selected) + 1:02}",
                    "selection": {
                        "method": "round-robin topical group, seeded QA hash, distinct validation articles",
                        "split": "validation",
                        "group": name,
                        "matched_groups": item["groups"],
                        "seeded_qa_hash": item["seeded_qa_hash"],
                        "reference_tokens": item["reference_tokens"],
                        "article_held_out_from_training": True,
                        "not_a_relevance_judgment": True,
                    },
                }
            )
            changed = True
            if len(selected) == policy["max_examples"]:
                break
        if not changed:
            raise ValueError(
                "Insufficient distinct eligible validation articles for the fixed panel: "
                + json.dumps(
                    {
                        "required": policy["max_examples"],
                        "selected": len(selected),
                        "counts": dict(counts),
                        "eligible_by_group": eligible_by_group,
                    },
                    sort_keys=True,
                )
            )
    selected_by_group = dict(Counter(item["selection"]["group"] for item in selected))
    selected.append(
        {
            "row": control,
            "name": "out_of_scope_control",
            "selection": {
                "method": "exact inspected negative-control ID",
                "split": "validation",
                "scope": "out_of_scope_control",
                "reason": policy["negative_control"]["reason"],
                "excluded_from_core_panel": True,
            },
        }
    )
    return {
        "cases": selected,
        "policy": {
            "identity": fingerprint(policy),
            "path": str(policy_path),
            "sha256": file_sha256(policy_path),
            "settings": policy,
        },
        "counts": {
            **dict(counts),
            "eligible_by_group": eligible_by_group,
            "selected_by_group": selected_by_group,
            "core_examples": policy["max_examples"],
            "negative_controls": 1,
        },
        "effective_reference_token_limit": reference_limit,
        "note": "Selection uses saved validation questions and references before generation. "
        "Lexical candidates are not human topic approval or a population benchmark. "
        "The inspected off-topic control is retained separately; no dataset is modified.",
    }
