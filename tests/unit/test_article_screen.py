"""Conservative bounded lead extraction and OR-based article screening."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from wikivector.source.article_screen import (
    ArticleScreener,
    ScreeningPolicy,
    ScreeningRule,
    extract_lead,
)


def screener(**changes) -> ArticleScreener:
    return ArticleScreener(
        ScreeningPolicy(
            rules=(ScreeningRule(rule_id="neural", pattern=r"\bneural networks?\b"),), **changes
        )
    )


def test_nested_layout_templates_hatnotes_and_comments_do_not_become_prose() -> None:
    source = """<!-- neural networks are only in this comment -->
{{short description|Neural networks}}
{{about|neural networks|the port|Harbor}}
{{Infobox settlement
| name = Port
| details = {{small|{{lang|en|neural networks}}}}
| value = {{{default|a value}}}
}}
'''Harbor''' is a shelter for boats.

== Computing ==
Neural networks are discussed only in a later section.
"""
    decision = screener().screen("Harbor", source)
    assert not decision.admitted and decision.reason == "no_match"
    assert decision.lead.status == "extracted"
    assert decision.lead.text == "Harbor is a shelter for boats."


def test_first_prose_preserves_unicode_labels_and_discards_citation_text() -> None:
    source = (
        "'''Café''' uses [[Artificial neural network|neural networks]]\n"
        '<ref name="a > b">This citation contains unrelated hidden words.</ref>'
        "with <strong>learned</strong> weights &amp; café data.\n\n"
        "This second paragraph is not part of the lead field."
    )
    decision = screener().screen("Example", source)
    assert decision.admitted and decision.matched_rule_ids == ("neural",)
    assert decision.lead.text == "Café uses neural networks with learned weights & café data."
    evidence = decision.matches[0]
    assert evidence.field == "lead" and evidence.matched_text == "neural networks"
    assert decision.lead.text[evidence.start : evidence.end] == evidence.matched_text


@pytest.mark.parametrize(
    "prefix",
    [
        "[[File:Diagram.svg|thumb|neural networks]]\n",
        "[[Image:Diagram.svg|neural networks]]\n[[Category:Neural networks]]\n",
        '{| class="infobox"\n| neural networks\n{|\n| nested cell\n|}\n|}\n',
        '<table class="infobox"><tr><td>neural networks</td></tr></table>\n',
        '<div class="hatnote">For neural networks, see another article.</div>\n',
        "__NOTOC__\n<!-- note -->\n",
    ],
)
def test_nonprose_leading_layout_is_skipped(prefix: str) -> None:
    decision = screener().screen("Harbor", prefix + "A harbor shelters boats.")
    assert not decision.admitted
    assert decision.lead.text == "A harbor shelters boats."


def test_html_paragraph_boundary_and_external_link_labels() -> None:
    result = extract_lead(
        "<p>A [https://example.invalid labelled link] uses <b>neural networks</b>.</p>"
        "<p>The next paragraph is omitted.</p>"
    )
    assert result.status == "extracted"
    assert result.text == "A labelled link uses neural networks."


@pytest.mark.parametrize(
    "source, reason",
    [
        ("", "no_leading_prose"),
        ("<!-- comment only -->", "no_leading_prose"),
        ("{{unknown lead|neural networks}} is an example.", "unexpanded_template"),
        ("{{Infobox|unclosed", "unclosed_or_deep_template"),
        ("<!-- unclosed", "unclosed_comment"),
        ("<ref>unclosed", "unclosed_html_block"),
        ("[[unclosed link", "unclosed_or_nested_link"),
        ("[[a|nested [[b]] link]]", "unclosed_or_nested_link"),
        ("{|\n| unclosed table", "unclosed_table"),
        ("== History ==\nA historical account.", "heading_or_list_before_lead"),
        ("<h2>History</h2>A historical account.", "heading_or_list_before_lead"),
        ("* An initial list item.", "heading_or_list_before_lead"),
        ('<span title="unclosed', "unclosed_html_tag"),
    ],
)
def test_unknown_lead_is_admitted_instead_of_being_an_implicit_rejection(
    source: str, reason: str
) -> None:
    result = screener().screen("Unrelated title", source)
    assert result.admitted and result.reason == "unknown_lead"
    assert result.lead.status == "unknown" and result.lead.reason == reason
    assert not result.matches


def test_scan_and_lead_limits_preserve_uncertain_articles() -> None:
    scan_limited = screener(max_scan_bytes=64).screen("Other", "{{Infobox|" + "x" * 1000000)
    assert scan_limited.admitted and scan_limited.reason == "unknown_lead"
    assert scan_limited.lead.source_prefix_truncated
    assert scan_limited.lead.scanned_bytes <= 64
    lead_limited = screener(max_lead_chars=16).screen(
        "Other", "A detailed introduction to unrelated material and then neural networks."
    )
    assert lead_limited.admitted and lead_limited.reason == "unknown_lead"
    assert lead_limited.lead.reason == "lead_character_limit"
    assert len(lead_limited.lead.text) <= 16


def test_completed_first_paragraph_is_known_even_when_later_source_exceeds_scan_limit() -> None:
    decision = screener(max_scan_bytes=64).screen(
        "Harbor", "A harbor shelters boats.\n\n" + "neural networks " * 100000
    )
    assert not decision.admitted
    assert decision.lead.status == "extracted" and decision.lead.source_prefix_truncated
    assert decision.lead.text == "A harbor shelters boats."


def test_nested_template_nowiki_braces_do_not_end_the_outer_template() -> None:
    result = extract_lead(
        "{{Infobox|value=<nowiki>}} {{not a template</nowiki>}}\nA harbor shelters boats."
    )
    assert result.status == "extracted" and result.text == "A harbor shelters boats."


def test_any_rule_can_admit_and_title_only_rules_do_not_depend_on_unknown_leads() -> None:
    policy = ScreeningPolicy(
        rules=(
            ScreeningRule(rule_id="title", pattern=r"\bprobability\b", scope="title"),
            ScreeningRule(rule_id="lead", pattern=r"\bneural networks?\b", scope="lead"),
        )
    )
    evaluator = ArticleScreener(policy)
    assert evaluator.screen("Probability", "A mathematical field.").matched_rule_ids == ("title",)
    assert evaluator.screen("Other", "It studies neural networks.").matched_rule_ids == ("lead",)
    assert evaluator.screen("Probability", "It studies neural networks.").matched_rule_ids == (
        "title",
        "lead",
    )
    title_only = ArticleScreener(ScreeningPolicy(rules=(policy.rules[0],)))
    result = title_only.screen("Harbor", "{{unfinished")
    assert not result.admitted and result.lead.status == "not_requested"


def test_unicode_case_flags_evidence_bounds_and_compile_once(monkeypatch) -> None:
    policy = ScreeningPolicy(rules=(ScreeningRule(rule_id="unicode", pattern=r"\bcafé\b"),))
    evaluator = ArticleScreener(policy)

    def no_compile(*args, **kwargs):
        pytest.fail("screening must reuse compiled rules")

    monkeypatch.setattr(re, "compile", no_compile)
    result = evaluator.screen("CAFÉ", "A café serves coffee.")
    assert result.matched_rule_ids == ("unicode",)
    assert {row.field for row in result.matches} == {"title", "lead"}
    assert all(len(row.context) <= 384 and len(row.matched_text) <= 256 for row in result.matches)


def test_invalid_rules_and_policy_changes_are_explicit() -> None:
    for pattern in ("(", ".*", ""):
        with pytest.raises(ValidationError):
            ScreeningRule(rule_id="bad", pattern=pattern)
    rule = ScreeningRule(rule_id="one", pattern=r"\bAI\b", ignore_case=False)
    with pytest.raises(ValidationError, match="unique"):
        ScreeningPolicy(rules=(rule, rule))
    policy = ScreeningPolicy(rules=(rule,))
    assert not ArticleScreener(policy).screen("ai", "An unrelated paragraph.").admitted
    changed = ScreeningPolicy(rules=(rule.model_copy(update={"ignore_case": True}),))
    assert changed.policy_sha256 != policy.policy_sha256
    assert ArticleScreener(changed).screen("ai", "An unrelated paragraph.").admitted
    assert ScreeningPolicy.model_validate_json(policy.model_dump_json()) == policy


def test_repository_screening_policy_uses_all_forty_query_ids() -> None:
    root = Path(__file__).parents[2]
    path = root / "configs/modern-ai-screening-v1.json"
    policy = ScreeningPolicy.model_validate_json(path.read_bytes())
    query_ids = {identifier for rule in policy.rules for identifier in rule.query_ids}
    assert len(query_ids) == 40
    assert len(policy.rules) == 45
    evaluator = ArticleScreener(policy)
    assert evaluator.screen("Deep learning", "A branch of machine learning.").admitted
    assert not evaluator.screen(
        "Transformer", "A transformer transfers electrical energy between circuits."
    ).admitted
    assert json.loads(path.read_text())["implementation"] == policy.implementation
