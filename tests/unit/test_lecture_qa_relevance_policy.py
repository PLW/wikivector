"""Lexical triage exposes collisions while preserving mathematical prerequisites."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from experiments.lecture_qa.relevance_policy import (
    assess_example,
    assess_passage,
    assess_qa,
    load_policy,
    parse_policy,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def policy():
    return load_policy(ROOT / "configs/lecture-qa-relevance-v1.json")


def test_policy_keeps_all_original_query_concepts_and_has_reproducible_identity(policy):
    with (ROOT / "docs/modern-ai-query-bank-v1.csv").open() as handle:
        expected = {row["phrase_id"] for row in csv.DictReader(handle)}
    represented = {query for rule in policy.spec["rules"] for query in rule["query_ids"]}
    assert len(expected) == 40
    assert expected <= represented
    assert policy.identity == parse_policy(json.loads(json.dumps(policy.spec))).identity
    changed = policy.spec
    changed["settings"]["context_window_chars"] += 1
    assert policy.identity != parse_policy(changed).identity


def test_public_spec_cannot_mutate_compiled_behavior_or_identity(policy):
    identity = policy.identity
    spec = policy.spec
    spec["rules"].clear()
    spec["settings"]["context_window_chars"] = 1
    assert policy.spec["rules"]
    assert policy.identity == identity
    result = assess_qa(policy, question="What is RoBERTa?", answer="It is a language model.")
    assert "nlp-bert" in result["matched_rule_ids"]


@pytest.mark.parametrize("name", ["Roberta Flack", "Roberta Capua", "Roberta Edgecombe Robb"])
def test_personal_roberta_is_not_bert_family_topic_evidence(policy, name):
    result = assess_example(
        policy,
        title=name,
        text=f"{name} held several professional roles and received awards during her career.",
        question=f"What roles did {name} hold?",
        answer="She was a co-founder and later served as president.",
    )
    assert result["priority"] == "high"
    assert result["stratum"] == "needs_review"
    assert result["passage"]["evidence_band"] == result["qa"]["evidence_band"] == "none"
    assert "ambiguous_term_without_context" in result["flags"]
    assert "nlp-bert" not in result["qa"]["matched_rule_ids"]
    assert result["human_approval"] is False


@pytest.mark.parametrize("model", ["RoBERTa", "roberta", "ROBERTA", "BERT"])
def test_bert_model_name_with_actual_language_context_is_retained_as_evidence(policy, model):
    result = assess_qa(
        policy,
        question=f"How is {model} pretrained?",
        answer=f"{model} is a transformer language model trained using masked language modeling.",
    )
    assert result["evidence_band"] == "core"
    assert "nlp-bert" in result["matched_rule_ids"]
    assert "ambiguous_term_without_context" not in result["flags"]


@pytest.mark.parametrize(
    "title,question,answer",
    [
        (
            "Anganwadi workers",
            "How does employment classification affect workers' protections?",
            "They are excluded from standard pay scales, pensions, and job protections.",
        ),
        (
            "Signal Festival",
            "Which event did the original video mapping projection commemorate?",
            "The projection commemorated the astronomical clock's 600th anniversary.",
        ),
        (
            "Stephen Ondra",
            "Which sectors does the collaboration bring together?",
            "Government, industry, and academia collaborate on healthcare and social services.",
        ),
        (
            "Internal Market Information System",
            "Who funded its development after 2010?",
            "The successor program funded its development and maintenance.",
        ),
        (
            "Shadow marks",
            "How does weather affect the visibility of shadow marks?",
            "Moisture affects reflected light and consequently changes visibility.",
        ),
    ],
)
def test_unrelated_qa_is_prioritized_without_inventing_a_rejection(policy, title, question, answer):
    result = assess_example(policy, title=title, text=answer, question=question, answer=answer)
    assert result["qa"]["evidence_band"] == "none"
    assert result["priority"] == "high"
    assert "qa_no_topic_evidence" in result["flags"]
    assert "decision" not in result
    assert "accepted" not in result
    assert "rejected" not in result


def test_entropy_requires_information_context_and_astrophysical_meaning_is_visible(policy):
    result = assess_example(
        policy,
        title="Entropy (astrophysics)",
        text="The astrophysical entropy parameter describes an ideal monatomic gas.",
        question="How is astrophysical entropy expressed in terms of temperature and density?",
        answer="It is expressed using the temperature and gas density of the plasma.",
    )
    assert result["qa"]["evidence_band"] == "none"
    assert "competing_domain_context" in result["flags"]
    assert "ambiguous_term_without_context" in result["flags"]
    information = assess_qa(
        policy,
        question="How does Shannon entropy quantify uncertainty?",
        answer="Information theory uses entropy to summarize a probability distribution.",
    )
    assert information["evidence_band"] == "foundation"
    assert not information["flags"]


def test_plant_receptors_are_not_computational_pattern_recognition(policy):
    biological = assess_qa(
        policy,
        question="How many plant pattern recognition receptors were found in rice?",
        answer="Genomic analysis predicted 370 plant pattern recognition receptors.",
    )
    assert biological["evidence_band"] == "none"
    assert "competing_domain_context" in biological["flags"]
    assert "pattern-recognition-computational" not in biological["matched_rule_ids"]
    computational = assess_qa(
        policy,
        question="What does statistical pattern recognition do?",
        answer="It uses learning algorithms to classify observations.",
    )
    assert computational["evidence_band"] == "core"
    assert "pattern-recognition-computational" in computational["matched_rule_ids"]


def test_communications_networks_do_not_imply_neural_networks(policy):
    result = assess_qa(
        policy,
        question="What communications topics were studied?",
        answer="Wireless networks, mobility management, optical networks, and optical switching.",
    )
    assert result["evidence_band"] == "none"
    assert "arch-neural-network" not in result["matched_rule_ids"]
    assert "competing_domain_context" in result["flags"]


@pytest.mark.parametrize(
    "concept",
    [
        "linear algebra",
        "singular value decomposition",
        "matrix calculus",
        "the Jacobian",
        "the chain rule",
        "convex optimization",
        "Bayesian inference",
        "conditional probability",
        "stochastic approximation",
        "the Robbins-Monro method",
        "Kullback-Leibler divergence",
        "the bias-variance tradeoff",
        "the universal approximation theorem",
        "probability distributions",
    ],
)
def test_named_foundations_need_no_literal_ai_term(policy, concept):
    result = assess_example(
        policy,
        title=concept,
        text=f"The following passage explains {concept} and its mathematical properties.",
        question=f"What does {concept} describe?",
        answer=f"The definition of {concept} identifies the objects and their relationships.",
    )
    assert result["passage"]["evidence_band"] == "foundation"
    assert result["qa"]["evidence_band"] == "foundation"
    assert result["priority"] == "routine"
    assert result["stratum"] == "foundation"


def test_pcfg_viterbi_application_keeps_general_algorithmic_foundations(policy):
    question = "How can the Viterbi parse of an RNA sequence be found under a PCFG?"
    answer = (
        "Dynamic programming variants of the CYK algorithm find the Viterbi parse as the "
        "most likely derivation. Inside-Outside sums the probabilities of derivations."
    )
    result = assess_example(
        policy,
        title="Probabilistic context-free grammar",
        text=answer,
        question=question,
        answer=answer,
    )
    assert result["qa"]["evidence_band"] == "foundation"
    assert result["priority"] == "routine"


def test_relevant_article_title_does_not_confer_evidence_on_an_unrelated_excerpt(policy):
    result = assess_passage(
        policy,
        title="Neural network",
        text="The founder was born in a small town and attended school there.",
    )
    assert result["evidence_band"] == "none"
    assert result["title_evidence_band"] == "core"
    assert "title_only_evidence" in result["flags"]


def test_relevant_passage_does_not_confer_evidence_on_an_unrelated_qa(policy):
    result = assess_example(
        policy,
        title="Neural network",
        text="The neural network used learned representations. Its author later won an award.",
        question="When did the author receive the award?",
        answer="The author received the award in 1994.",
    )
    assert result["passage"]["evidence_band"] == "core"
    assert result["qa"]["evidence_band"] == "none"
    assert result["priority"] == "high"


def test_formula_dominance_is_a_separate_review_flag_for_allowed_math(policy):
    formula = (
        r"For \(\boldsymbol{Y}=(Y_1,\ldots,Y_k)\), the joint density is "
        r"\[f(y_1,\ldots,y_k)=\delta^\nu\sum_{n=0}^{\infty}"
        r"\frac{(1-\delta)^n\prod_{i=1}^k(\mu_i\lambda_i^{-\nu-n})}"
        r"{[\Gamma(\nu+n)]^{k-1}\Gamma(\nu)n!}"
        r"\exp\!\left\{(\nu+n)\sum_{i=1}^k\mu_i y_i"
        r"-\sum_{i=1}^k\frac{e^{\mu_i y_i}}{\lambda_i}\right\}.\]"
        " The density is an infinite series."
    )
    result = assess_example(
        policy,
        title="Multivariate log-gamma distribution",
        text="A random vector has a joint probability density defined by an infinite series.",
        question="What is the joint probability density of a random vector?",
        answer=formula,
    )
    assert result["qa"]["evidence_band"] == "foundation"
    assert result["priority"] == "medium"
    assert "formula_dominated" in result["flags"]
    assert result["stratum"] == "formula_or_ambiguity"
    assert result["human_approval"] is False


def test_small_explanatory_formula_is_allowed(policy):
    result = assess_qa(
        policy,
        question="Why use a linear algebra representation?",
        answer=r"A vector space supports sums such as \(x+y\), which combine two observations.",
    )
    assert result["evidence_band"] == "foundation"
    assert "formula_dominated" not in result["flags"]


def test_competing_domain_never_erases_positive_evidence(policy):
    result = assess_example(
        policy,
        title="Machine learning in wireless networks",
        text="Neural networks predict congestion in wireless networks.",
        question="How can neural networks predict congestion in wireless networks?",
        answer="The neural network learns patterns in previous traffic observations.",
    )
    assert result["qa"]["evidence_band"] == "core"
    assert "competing_domain_context" in result["flags"]
    assert result["priority"] == "high"
    assert result["human_approval"] is False


def test_match_evidence_points_to_the_original_text_and_limits_are_reported(policy):
    text = "A neural network differs from a neural network and another neural network."
    result = assess_passage(policy, title="", text=text)
    assert result["evidence_truncated"] is True
    matches = [row for row in result["matches"] if row["rule_id"] == "arch-neural-network"]
    assert len(matches) == 2
    for match in matches:
        assert match["field"] == "passage"
        assert text[match["start"] : match["end"]] == match["matched_text"]


def test_context_distance_is_configurable_and_not_borrowed_from_a_distant_mention(policy):
    question = "Who was Roberta?"
    answer = (
        "A performer. " + "Unrelated words. " * 30 + "A language model was discussed elsewhere."
    )
    result = assess_qa(policy, question=question, answer=answer)
    assert "nlp-bert" not in result["matched_rule_ids"]
    assert "ambiguous_term_without_context" in result["flags"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda spec: spec.update(unknown=True),
        lambda spec: spec.update(schema_version=True),
        lambda spec: spec["settings"].update(context_window_chars=0),
        lambda spec: spec["settings"].update(max_matches_per_rule=True),
        lambda spec: spec["rules"].append(copy.deepcopy(spec["rules"][0])),
        lambda spec: spec["rules"][0].update(band="approved"),
        lambda spec: spec["rules"][0].update(pattern="["),
        lambda spec: spec["rules"][0].update(pattern=".*"),
        lambda spec: spec["rules"][0].update(ignore_case=1),
        lambda spec: spec["rules"][0].update(query_ids=["same", "same"]),
        lambda spec: spec["ambiguities"][0].pop("context_pattern"),
        lambda spec: spec["formula"].update(minimum_math_fraction=float("nan")),
        lambda spec: spec["formula"].update(minimum_math_fraction=True),
        lambda spec: spec["formula"].update(minimum_latex_commands=0),
    ],
)
def test_invalid_policy_is_rejected(policy, mutation):
    spec = policy.spec
    mutation(spec)
    with pytest.raises(ValueError):
        parse_policy(spec)


def test_input_limit_is_explicit_and_does_not_truncate_for_a_false_decision(policy):
    spec = policy.spec
    spec["settings"]["max_input_chars"] = 100
    limited = parse_policy(spec)
    with pytest.raises(ValueError, match="never silently truncates"):
        assess_passage(limited, title="", text="x" * 101)


def test_empty_text_is_triaged_for_review(policy):
    result = assess_example(policy, title="", text="", question="", answer="")
    assert result["priority"] == "high"
    assert result["qa"]["evidence_band"] == "none"
    assert result["qa"]["formula_statistics"]["math_fraction"] == 0
