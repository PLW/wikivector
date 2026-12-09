"""Configurable lexical triage for a saved passage and its generated QA.

Topic evidence prioritizes human audit; it is neither a semantic relevance
probability nor permission to accept or discard a training example. The passage
and QA are assessed independently so that a relevant title or article cannot
silently confer relevance on an unrelated question.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import fingerprint

VERSION = "lecture-qa-relevance-policy.v1"
BANDS = ("none", "foundation", "core")


@dataclass(frozen=True)
class _Rule:
    rule_id: str
    pattern: re.Pattern[str]
    context_pattern: re.Pattern[str] | None
    band: str | None
    query_ids: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class RelevancePolicy:
    """A compiled policy whose public specification is a defensive copy."""

    _spec: dict[str, Any]
    identity: str
    _rules: tuple[_Rule, ...]
    _ambiguities: tuple[_Rule, ...]
    _domains: tuple[_Rule, ...]

    @property
    def spec(self) -> dict[str, Any]:
        return copy.deepcopy(self._spec)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _integer(value: Any, name: str, lower: int, upper: int) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer from {lower} to {upper}")


def _pattern(value: Any, name: str, ignore_case: bool) -> re.Pattern[str]:
    value = _text(value, name)
    if len(value) > 8000:
        raise ValueError(f"{name} exceeds 8000 characters")
    try:
        result = re.compile(value, re.IGNORECASE if ignore_case else 0)
    except re.error as error:
        raise ValueError(f"Invalid {name}: {error}") from error
    if result.search("") is not None:
        raise ValueError(f"{name} must not match empty text")
    return result


def parse_policy(spec: dict[str, Any]) -> RelevancePolicy:
    """Validate an explicit policy without reading files or loading a model."""
    fields = {
        "schema_version",
        "version",
        "description",
        "scope",
        "settings",
        "rules",
        "ambiguities",
        "competing_domains",
        "formula",
    }
    if (
        not isinstance(spec, dict)
        or set(spec) != fields
        or type(spec["schema_version"]) is not int
        or spec["schema_version"] != 1
        or spec["version"] != VERSION
    ):
        raise ValueError("Expected a complete lecture QA relevance policy schema_version=1")
    _text(spec["description"], "description")
    _text(spec["scope"], "scope")
    settings = spec["settings"]
    bounds = {
        "context_window_chars": (1, 2000),
        "evidence_context_chars": (0, 500),
        "max_matches_per_rule": (1, 20),
        "max_input_chars": (100, 1000000),
    }
    if not isinstance(settings, dict) or set(settings) != set(bounds):
        raise ValueError("Unknown or missing relevance policy settings")
    for name, (lower, upper) in bounds.items():
        _integer(settings[name], name, lower, upper)
    formula = spec["formula"]
    if not isinstance(formula, dict) or set(formula) != {
        "minimum_math_chars",
        "minimum_math_fraction",
        "minimum_latex_commands",
    }:
        raise ValueError("Unknown or missing formula triage settings")
    _integer(formula["minimum_math_chars"], "minimum_math_chars", 1, 100000)
    _integer(formula["minimum_latex_commands"], "minimum_latex_commands", 1, 1000)
    fraction = formula["minimum_math_fraction"]
    if type(fraction) not in {int, float} or not 0 < fraction <= 1:
        raise ValueError("minimum_math_fraction must be finite and in (0, 1]")

    all_ids: set[str] = set()

    def rules(name: str) -> tuple[_Rule, ...]:
        values = spec[name]
        if not isinstance(values, list) or len(values) > 200 or (name == "rules" and not values):
            raise ValueError(f"{name} must be an array of at most 200 rules")
        compiled = []
        for value in values:
            required = {"rule_id", "pattern", "ignore_case", "description"}
            optional = {"context_pattern"}
            if name == "rules":
                required |= {"band", "query_ids"}
            if not isinstance(value, dict) or not required <= set(value) <= required | optional:
                raise ValueError(f"Unknown or missing fields in {name} rule")
            rule_id = _text(value["rule_id"], "rule_id")
            if rule_id in all_ids:
                raise ValueError(f"Duplicate relevance rule_id: {rule_id}")
            all_ids.add(rule_id)
            if type(value["ignore_case"]) is not bool:
                raise ValueError("ignore_case must be a boolean")
            band = value.get("band")
            if name == "rules" and band not in {"core", "foundation"}:
                raise ValueError("Topic rule band must be core or foundation")
            query_ids = value.get("query_ids", [])
            if not isinstance(query_ids, list) or any(
                not isinstance(item, str) or not item.strip() for item in query_ids
            ):
                raise ValueError("query_ids must be an array of nonempty strings")
            if len(set(query_ids)) != len(query_ids):
                raise ValueError("query_ids must be unique within a relevance rule")
            context = value.get("context_pattern")
            if name == "ambiguities" and context is None:
                raise ValueError("Ambiguous terms require an explicit context_pattern")
            compiled.append(
                _Rule(
                    rule_id=rule_id,
                    pattern=_pattern(value["pattern"], f"{rule_id}.pattern", value["ignore_case"]),
                    context_pattern=_pattern(
                        context, f"{rule_id}.context_pattern", value["ignore_case"]
                    )
                    if context is not None
                    else None,
                    band=band,
                    query_ids=tuple(query_ids),
                    description=_text(value["description"], f"{rule_id}.description"),
                )
            )
        return tuple(compiled)

    topics, ambiguities, domains = rules("rules"), rules("ambiguities"), rules("competing_domains")
    saved = copy.deepcopy(spec)
    return RelevancePolicy(saved, fingerprint(saved), topics, ambiguities, domains)


def load_policy(path: str | Path) -> RelevancePolicy:
    """Read a local policy; no network, tokenizer, or model is used."""
    with Path(path).expanduser().open(encoding="utf-8") as source:
        return parse_policy(json.load(source))


def _assess(policy: RelevancePolicy, text: str, field: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError(f"{field} must be text")
    settings = policy._spec["settings"]
    if len(text) > settings["max_input_chars"]:
        raise ValueError(f"{field} exceeds max_input_chars; audit never silently truncates input")
    matches: list[dict[str, Any]] = []
    flags: set[str] = set()
    found_bands: set[str] = set()
    topic_ids: set[str] = set()
    query_ids: set[str] = set()
    evidence_truncated = False
    for kind, rules in (
        ("topic", policy._rules),
        ("ambiguity", policy._ambiguities),
        ("competing_domain", policy._domains),
    ):
        for rule in rules:
            count = 0
            for match in rule.pattern.finditer(text):
                start, end = match.span()
                if start == end:
                    raise ValueError(f"Relevance rule {rule.rule_id} matched an empty span")
                radius = settings["context_window_chars"]
                context = text[max(0, start - radius) : min(len(text), end + radius)]
                contextual = rule.context_pattern is None or bool(
                    rule.context_pattern.search(context)
                )
                # A positive rule requires its context; an ambiguity is recorded
                # precisely when that disambiguating context is absent.
                if (kind == "ambiguity" and contextual) or (kind != "ambiguity" and not contextual):
                    continue
                if kind == "topic":
                    found_bands.add(str(rule.band))
                    topic_ids.add(rule.rule_id)
                    query_ids.update(rule.query_ids)
                elif kind == "ambiguity":
                    flags.add("ambiguous_term_without_context")
                else:
                    flags.add("competing_domain_context")
                if count >= settings["max_matches_per_rule"]:
                    evidence_truncated = True
                    break
                radius = settings["evidence_context_chars"]
                matches.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": kind,
                        "band": rule.band,
                        "field": field,
                        "start": start,
                        "end": end,
                        "matched_text": match[0],
                        "context": text[max(0, start - radius) : min(len(text), end + radius)],
                        "description": rule.description,
                    }
                )
                count += 1
    band = next((value for value in reversed(BANDS) if value in found_bands), "none")
    return {
        "evidence_band": band,
        "flags": sorted(flags),
        "matched_rule_ids": sorted(topic_ids),
        "matching_query_ids": sorted(query_ids),
        "matches": matches,
        "evidence_truncated": evidence_truncated,
    }


def assess_passage(policy: RelevancePolicy, *, title: str, text: str) -> dict[str, Any]:
    """Assess actual excerpt text; title evidence is reported separately."""
    passage = _assess(policy, text, "passage")
    title_result = _assess(policy, title, "title")
    flags = set(passage["flags"]) | set(title_result["flags"])
    if passage["evidence_band"] == "none":
        flags.add("passage_no_topic_evidence")
        if title_result["evidence_band"] != "none":
            flags.add("title_only_evidence")
    return {
        **passage,
        "title_evidence_band": title_result["evidence_band"],
        "title_matched_rule_ids": title_result["matched_rule_ids"],
        "title_matching_query_ids": title_result["matching_query_ids"],
        "flags": sorted(flags),
        "matches": title_result["matches"] + passage["matches"],
        "evidence_truncated": passage["evidence_truncated"] or title_result["evidence_truncated"],
    }


_MATH_SPAN = re.compile(r"\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|(?<!\\)\$[^\n$]+\$")
_LATEX_COMMAND = re.compile(
    r"\\(?:frac|sum|prod|int|exp|Gamma|delta|nu|lambda|mu|boldsymbol|left|right)\b"
)


def assess_qa(policy: RelevancePolicy, *, question: str, answer: str) -> dict[str, Any]:
    """Assess a QA pair without borrowing topical evidence from its source."""
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("question and answer must be text")
    result = _assess(policy, question + "\n" + answer, "qa")
    flags = set(result["flags"])
    if result["evidence_band"] == "none":
        flags.add("qa_no_topic_evidence")
    formula = policy._spec["formula"]
    math_chars = sum(match.end() - match.start() for match in _MATH_SPAN.finditer(answer))
    fraction = math_chars / max(1, len(answer))
    latex_commands = len(_LATEX_COMMAND.findall(answer))
    if (
        math_chars >= formula["minimum_math_chars"]
        and fraction >= formula["minimum_math_fraction"]
        and latex_commands >= formula["minimum_latex_commands"]
    ):
        flags.add("formula_dominated")
    return {
        **result,
        "flags": sorted(flags),
        "formula_statistics": {
            "math_chars": math_chars,
            "answer_chars": len(answer),
            "math_fraction": round(fraction, 6),
            "latex_commands": latex_commands,
        },
    }


def assess_example(
    policy: RelevancePolicy, *, title: str, text: str, question: str, answer: str
) -> dict[str, Any]:
    """Prioritize review; every stratum remains eligible for human sampling."""
    passage = assess_passage(policy, title=title, text=text)
    qa = assess_qa(policy, question=question, answer=answer)
    flags = set(passage["flags"]) | set(qa["flags"])
    if (
        passage["evidence_band"] == "none"
        or qa["evidence_band"] == "none"
        or "competing_domain_context" in flags
    ):
        priority, stratum = "high", "needs_review"
    elif flags:
        priority, stratum = "medium", "formula_or_ambiguity"
    else:
        priority = "routine"
        stratum = "foundation" if qa["evidence_band"] == "foundation" else "core"
    return {
        "policy_identity": policy.identity,
        "priority": priority,
        "stratum": stratum,
        "flags": sorted(flags),
        "passage": passage,
        "qa": qa,
        "human_approval": False,
        "note": "Lexical audit triage only; absence of a term is not proof of irrelevance.",
    }
