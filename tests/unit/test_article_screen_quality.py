"""Versioned, inexpensive article quality gates before passage construction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from wikivector.source.article_quality import ArticleQualityPolicy, assess_article_quality
from wikivector.source.article_screen import (
    ArticleScreenDecision,
    ArticleScreener,
    ScreeningPolicy,
    ScreeningRule,
    extract_lead,
)


def policy(*, quality=None, unknown="reject", **changes) -> ScreeningPolicy:
    return ScreeningPolicy(
        implementation="wikivector.article-screen.v2",
        rules=(ScreeningRule(rule_id="neural", pattern=r"\bneural networks?\b"),),
        quality=ArticleQualityPolicy(unknown_quality_action="reject", **(quality or {})),
        unknown_lead_action=unknown,
        **changes,
    )


def prose(words: int) -> str:
    return "Neural networks " + " ".join(["learn"] * (words - 2)) + "."


def test_v1_policy_hash_and_decision_serialization_are_frozen() -> None:
    path = Path(__file__).parents[2] / "configs/modern-ai-screening-v1.json"
    old = ScreeningPolicy.model_validate_json(path.read_bytes())
    assert old.policy_sha256 == "3abc255c65c80bb823770b267bf8f87c436721abe9a58cbc33d4c991a061e2b7"
    assert "quality" not in old.model_dump()
    assert "unknown_lead_action" not in old.model_dump()
    assert ScreeningPolicy.model_validate(old).policy_sha256 == old.policy_sha256
    decision = ArticleScreener(old).screen("Harbor", "{{EngvarB}}\nA harbor shelters boats.")
    assert decision.reason == "unknown_lead"
    saved = decision.model_dump_json()
    assert "quality" not in json.loads(saved)
    assert ArticleScreenDecision.model_validate_json(saved).model_dump_json() == saved
    assert (
        ScreeningPolicy.model_validate_json(old.model_dump_json()).policy_sha256
        == old.policy_sha256
    )


def test_versions_require_explicit_settings_and_every_quality_setting_changes_identity() -> None:
    rule = ScreeningRule(rule_id="one", pattern="neural")
    for field in ("quality", "unknown_lead_action"):
        with pytest.raises(ValidationError, match="v1"):
            ScreeningPolicy(rules=(rule,), **{field: None})
    with pytest.raises(ValidationError, match="v2"):
        ScreeningPolicy(implementation="wikivector.article-screen.v2", rules=(rule,))
    with pytest.raises(ValidationError, match="unknown_quality_action"):
        ArticleQualityPolicy()
    baseline = policy()
    for field, value in {
        "min_article_words": 151,
        "min_article_bytes": 1,
        "min_article_sentences": 1,
        "reject_empty_lead": False,
        "reject_stub_templates": False,
        "max_scan_bytes": 1024,
    }.items():
        changed = policy(quality={field: value})
        assert changed.policy_sha256 != baseline.policy_sha256
    assert policy(unknown="keep").policy_sha256 != baseline.policy_sha256
    with pytest.raises(ValidationError):
        policy(quality={"min_article_words": -1})


def test_unmatched_unknown_leads_are_rejected_without_quality_scan(monkeypatch) -> None:
    import wikivector.source.article_screen as module

    def forbidden(*args, **kwargs):
        pytest.fail("no-match articles must not incur the whole-prefix quality scan")

    monkeypatch.setattr(module, "assess_article_quality", forbidden)
    evaluator = ArticleScreener(policy())
    unknown = evaluator.screen("Other", "{{unknown|hidden words}} An unrelated lead.")
    assert not unknown.admitted and unknown.reason == "unknown_lead_rejected"
    assert unknown.quality is None
    plain = evaluator.screen("Other", "An unrelated lead.")
    assert not plain.admitted and plain.reason == "no_match" and plain.quality is None


def test_keep_unknown_remains_an_explicit_option_with_quality_gates() -> None:
    evaluator = ArticleScreener(policy(unknown="keep", quality={"min_article_words": 0}))
    decision = evaluator.screen("Other", "{{unknown|hidden words}} An unrelated lead.")
    assert decision.admitted and decision.reason == "unknown_lead"
    assert decision.quality is not None and decision.quality.status == "pass"


@pytest.mark.parametrize("markup", ["{{IPAc-en|h|a}}", "{{EngvarB}}", "{{Citation needed}}"])
def test_v2_benign_templates_do_not_create_unknown_leads(markup: str) -> None:
    text = f"A harbor {markup} shelters boats."
    assert extract_lead(text).status == "unknown"
    extracted = extract_lead(text, version=2)
    assert extracted.status == "extracted" and extracted.text == "A harbor shelters boats."
    decision = ArticleScreener(policy()).screen("Harbor", text)
    assert not decision.admitted and decision.reason == "no_match"


def test_v2_nested_image_caption_is_skipped_and_inline_language_keeps_visible_text() -> None:
    image = "[[File:Harbor.jpg|thumb|A [[neural network]] in {{lang|en|the caption}}]]\n"
    assert extract_lead(image + "A harbor shelters boats.").status == "unknown"
    clean = extract_lead(image + "A harbor shelters boats.", version=2)
    assert clean.status == "extracted" and clean.text == "A harbor shelters boats."
    evaluator = ArticleScreener(policy(quality={"min_article_words": 0}))
    assert not evaluator.screen("Harbor", image + "A harbor shelters boats.").admitted
    decision = evaluator.screen(
        "Example", "This uses {{lang|en|[[neural network|neural networks]]}}."
    )
    assert decision.admitted and decision.lead.text == "This uses neural networks."


@pytest.mark.parametrize("words, admitted", [(149, False), (150, True), (151, True)])
def test_default_word_floor_boundary_and_capped_counts(words: int, admitted: bool) -> None:
    decision = ArticleScreener(policy()).screen("Example", prose(words))
    assert decision.admitted is admitted
    assert decision.quality is not None
    assert decision.quality.article_words == min(words, 150)
    assert decision.quality.counts_exact is (words <= 150)
    assert decision.quality.counts_capped is (words > 150)
    assert decision.quality.reason == (None if admitted else "short_article")


def test_short_first_paragraph_does_not_reject_substantial_article() -> None:
    text = "Neural networks learn.\n\n== Applications ==\n" + " ".join(["learning"] * 160) + "."
    decision = ArticleScreener(policy()).screen("Example", text)
    assert decision.admitted and decision.lead.text == "Neural networks learn."
    assert decision.quality is not None and decision.quality.article_words == 150


def test_html_paragraph_boundaries_do_not_join_words() -> None:
    evaluator = ArticleScreener(policy(quality={"min_article_words": 3}))
    decision = evaluator.screen("Example", "<p>Neural networks</p><div>learn.</div>")
    assert decision.admitted
    assert decision.quality is not None and decision.quality.article_words == 3


@pytest.mark.parametrize(
    "metadata",
    [
        "{{Infobox|data=WORDS}}",
        "[[File:Image.png|thumb|WORDS]]",
        "<ref>WORDS</ref>",
        '<div class="navbox">WORDS</div>',
        '<span class="infobox metadata">WORDS</span>',
        "<!-- WORDS -->",
        "<nowiki>WORDS</nowiki>",
        "__NOTOC__",
    ],
)
def test_metadata_does_not_satisfy_prose_floor(metadata: str) -> None:
    source = metadata.replace("WORDS", " ".join(["metadata"] * 200)) + "\nNeural networks learn."
    evidence = assess_article_quality(
        source,
        lead_text="Neural networks learn.",
        policy=ArticleQualityPolicy(unknown_quality_action="reject"),
    )
    assert evidence.status == "fail" and evidence.reason == "short_article"
    assert evidence.article_words == 3


def test_lists_headings_and_appendices_do_not_pad_main_prose() -> None:
    source = "Neural networks learn.\n\n== " + "heading " * 200 + "==\n* " + "list " * 200
    source += "\n\n== References ==\n" + "references " * 200
    decision = ArticleScreener(policy()).screen("Example", source)
    assert not decision.admitted and decision.reason == "short_article"
    assert decision.quality is not None and decision.quality.article_words == 3


def test_stub_at_end_is_detected_even_after_word_floor_is_met() -> None:
    text = prose(200) + "\n\n{{Neural-network-stub}}"
    decision = ArticleScreener(policy()).screen("Example", text)
    assert not decision.admitted and decision.reason == "stub_article"
    assert decision.quality is not None
    assert decision.quality.stub_templates == ("neural-network-stub",)
    assert decision.quality.article_words == 150
    assert (
        ArticleScreener(policy(quality={"reject_stub_templates": False}))
        .screen("Example", text)
        .admitted
    )


@pytest.mark.parametrize(
    "example",
    [
        "<!-- {{topic-stub}} -->",
        "<nowiki>{{topic-stub}}</nowiki>",
        "{{Infobox|example={{topic-stub}}}}",
        "<pre>{{topic-stub}}</pre>",
    ],
)
def test_quoted_or_nested_stub_examples_are_not_stub_markers(example: str) -> None:
    decision = ArticleScreener(policy()).screen("Example", prose(200) + "\n\n" + example)
    assert decision.admitted
    assert decision.quality is not None and decision.quality.stub_templates == ()


def test_all_enabled_minima_are_required_and_zero_disables_metric() -> None:
    evaluator = ArticleScreener(
        policy(
            quality={"min_article_words": 3, "min_article_bytes": 30, "min_article_sentences": 2}
        )
    )
    short = evaluator.screen("Example", "Neural networks learn.")
    assert not short.admitted and short.reason == "short_article"
    enough = evaluator.screen("Example", "Neural networks learn. Models improve.")
    assert enough.admitted
    assert enough.quality is not None and enough.quality.measured_metrics == (
        "words",
        "bytes",
        "sentences",
    )
    disabled = ArticleScreener(policy(quality={"min_article_words": 0})).screen(
        "Example", "Neural networks."
    )
    assert disabled.admitted
    assert disabled.quality is not None and disabled.quality.measured_metrics == ()


def test_quality_budget_does_not_mislabel_unseen_prose_as_short() -> None:
    source = "{{Infobox|metadata=" + "x" * 100 + "}}\n" + prose(200)
    evaluator = ArticleScreener(policy(quality={"max_scan_bytes": 64}))
    decision = evaluator.screen("Neural networks", source)
    assert not decision.admitted and decision.reason == "unknown_quality"
    assert decision.quality is not None and decision.quality.status == "unknown"
    assert decision.quality.source_prefix_truncated and decision.quality.scanned_bytes <= 64
    assert not decision.quality.counts_exact


def test_known_lower_bound_can_pass_and_stub_scope_remains_explicit() -> None:
    text = prose(30) + "\n\n" + "x" * 1000 + "\n{{topic-stub}}"
    decision = ArticleScreener(
        policy(quality={"min_article_words": 3, "max_scan_bytes": 64})
    ).screen("Example", text)
    assert decision.admitted
    assert decision.quality is not None and decision.quality.source_prefix_truncated
    assert decision.quality.stub_templates == () and not decision.quality.counts_exact


def test_unknown_content_is_not_proven_short_and_unknown_action_is_explicit() -> None:
    text = "Neural networks {{custom prose|" + "hidden " * 200 + "}} learn."
    rejected = ArticleScreener(policy()).screen("Example", text)
    assert not rejected.admitted and rejected.reason == "unknown_quality"
    kept_policy = policy().model_copy(
        update={"quality": ArticleQualityPolicy(unknown_quality_action="keep")}
    )
    kept = ArticleScreener(kept_policy).screen("Example", text)
    assert kept.admitted and kept.reason == "matched_rule"
    assert kept.quality is not None and kept.quality.status == "unknown"


def test_empty_lead_distinguishes_known_absence_from_extraction_uncertainty() -> None:
    evaluator = ArticleScreener(policy())
    empty = evaluator.screen("Neural networks", "<!-- no prose -->")
    assert not empty.admitted and empty.reason == "empty_lead"
    assert empty.quality is not None and empty.quality.checked_scope == "lead-only"
    uncertain = evaluator.screen("Neural networks", "{{Infobox|unclosed")
    assert not uncertain.admitted and uncertain.reason == "unknown_quality"
    assert uncertain.quality is not None and uncertain.quality.status == "unknown"
    bounded = ArticleScreener(policy(max_scan_bytes=64)).screen(
        "Neural networks", "{{Infobox|x=" + "x" * 100 + "}}\n" + prose(200)
    )
    assert not bounded.admitted and bounded.reason == "unknown_quality"
    assert bounded.lead.source_prefix_truncated


def test_title_only_rule_still_extracts_lead_when_empty_gate_enabled() -> None:
    selected = policy().model_copy(
        update={"rules": (ScreeningRule(rule_id="title", pattern="Neural", scope="title"),)}
    )
    decision = ArticleScreener(selected).screen("Neural networks", prose(200))
    assert decision.admitted and decision.lead.status == "extracted"


def test_title_only_rule_never_admits_a_nonmatching_title_via_quality_lead_uncertainty() -> None:
    selected = policy(unknown="keep", quality={"min_article_words": 4}).model_copy(
        update={"rules": (ScreeningRule(rule_id="title", pattern="Neural", scope="title"),)}
    )
    evaluator = ArticleScreener(selected)
    decision = evaluator.screen("Harbor", "{{mystery}} A harbor shelters fishing boats.")
    assert decision.lead.status == "unknown"
    assert not decision.admitted and decision.reason == "no_match" and decision.quality is None
    positive = evaluator.screen("Neural networks", "A short description.")
    assert not positive.admitted and positive.reason == "short_article"
    assert positive.quality is not None
