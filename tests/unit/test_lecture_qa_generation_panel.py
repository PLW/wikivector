"""A development panel is fixed by source metadata before any model output exists."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import generation_panel as panel
from experiments.lecture_qa.common import file_sha256, read_json, write_json
from tests.unit.test_lecture_qa_train import HarmonyTokenizer, config, qa, write_rows

POLICY = Path(__file__).resolve().parents[2] / "configs/lecture-qa-generation-panel-v1.json"
CONTROL_ID = "00457c0244a965b7e3a68c98e0c94a2d45fb30ec81e5b7ab7367592f75915fbe"


def example(identifier, document, question, answer):
    row = qa(identifier, document, answer)
    row["question"] = question
    row["messages"][1]["content"] = question
    return row


@pytest.fixture
def setup(tmp_path):
    settings = config(tmp_path)
    training = [qa("train-row", "training-only-article", "A training answer.")]
    validation = [
        example(
            CONTROL_ID,
            "guard-theory",
            "What changes do cellular guards sense?",
            "Examples include changes to the cytoskeleton.",
        ),
        example(
            "architecture-a",
            "article-a",
            "How does self-attention combine tokens?",
            "Self-attention combines token representations using learned attention weights.",
        ),
        example(
            "architecture-b",
            "article-a",
            "Why use multi-head attention?",
            "Multi-head attention can represent different relationships.",
        ),
        example(
            "training",
            "article-b",
            "Why does stochastic gradient descent use mini-batches?",
            "Mini-batches estimate gradients using part of the training dataset.",
        ),
        example(
            "tokens",
            "article-c",
            "How does byte-pair encoding construct a vocabulary?",
            "Byte-pair encoding repeatedly merges frequent adjacent token pairs.",
        ),
        example(
            "retrieval",
            "article-d",
            "What does BM25 estimate for information retrieval?",
            "BM25 scores documents using query term matches and document statistics.",
        ),
        example(
            "reinforcement",
            "article-e",
            "What does a Markov decision process describe?",
            "A Markov decision process represents states, actions, transitions and rewards.",
        ),
        example(
            "generative",
            "article-f",
            "What is a variational autoencoder?",
            "Variational autoencoders learn probabilistic latent representations.",
        ),
        example(
            "biology",
            "article-g",
            "How do plant pattern recognition receptors work?",
            "Proteins recognize molecular patterns associated with pathogens.",
        ),
        example(
            "entropy",
            "article-h",
            "What is astrophysical entropy?",
            "Entropy concerns thermodynamic properties of a gas.",
        ),
        example("reference-long", "article-i", "Why is self-attention useful here?", "x" * 300),
        example(
            "prompt-long",
            "article-j",
            "How does self-attention " + "word " * 500,
            "Self-attention uses weighted token representations.",
        ),
    ]
    write_rows(settings["data"]["train_jsonl"], training)
    write_rows(settings["data"]["validation_jsonl"], validation)
    runtime = SimpleNamespace(config=settings, tokenizer=HarmonyTokenizer())
    return SimpleNamespace(
        settings=settings,
        training=training,
        validation=validation,
        runtime=runtime,
        reload={"id": CONTROL_ID},
    )


def select(setup, **kwargs):
    return panel.select_dev_panel(setup.runtime, setup.reload, POLICY, kwargs.get("budget", 384))


def test_round_robin_has_distinct_heldout_articles_and_retains_control(setup):
    paths = [Path(setup.settings["data"][key]) for key in ("train_jsonl", "validation_jsonl")]
    hashes = [file_sha256(path) for path in paths]
    result = select(setup)
    core = result["cases"][:-1]
    assert [case["selection"]["group"] for case in core] == [
        "architectures",
        "training",
        "language_and_tokens",
        "retrieval",
    ]
    assert len({case["row"]["document_id"] for case in result["cases"]}) == 5
    assert all(case["selection"]["article_held_out_from_training"] for case in core)
    assert all(case["selection"]["not_a_relevance_judgment"] for case in core)
    assert result["cases"][-1]["name"] == "out_of_scope_control"
    assert result["cases"][-1]["row"]["id"] == CONTROL_ID
    assert result["cases"][-1]["selection"]["excluded_from_core_panel"]
    assert result["counts"]["reference_too_long"] == 1
    assert result["counts"]["prompt_too_long"] == 1
    assert result["counts"]["no_core_topic_evidence"] == 2
    assert not {"biology", "entropy", "reference-long", "prompt-long"} & {
        case["row"]["id"] for case in core
    }
    assert [file_sha256(path) for path in paths] == hashes


def test_selection_is_independent_of_source_file_order(setup):
    first = select(setup)
    write_rows(setup.settings["data"]["validation_jsonl"], list(reversed(setup.validation)))
    second = select(setup)
    assert first == second


def test_unrelated_model_output_in_reload_report_cannot_change_selection(setup):
    first = select(setup)
    setup.reload.update(answer="A claimed excellent model answer.", ended_with_turn_token=True)
    assert select(setup) == first


def test_training_article_overlap_is_rejected(setup):
    setup.validation[1]["document_id"] = setup.training[0]["document_id"]
    write_rows(setup.settings["data"]["validation_jsonl"], setup.validation)
    with pytest.raises(ValueError, match="source articles"):
        select(setup)


def test_insufficient_distinct_articles_does_not_shrink_panel(setup):
    rows = setup.validation[:3]
    write_rows(setup.settings["data"]["validation_jsonl"], rows)
    with pytest.raises(ValueError, match='"required": 4'):
        select(setup)


def test_control_scope_is_pinned_to_inspected_question(setup):
    setup.reload["id"] = "architecture-a"
    with pytest.raises(ValueError, match="inspected negative control"):
        select(setup)


def test_reference_limit_includes_room_for_turn_ending(setup):
    with pytest.raises(ValueError, match="Insufficient distinct"):
        select(setup, budget=8)


def test_policy_seed_and_patterns_are_configurable(setup, tmp_path):
    policy = read_json(POLICY)
    policy["seed"] = "another-preregistered-seed"
    policy["groups"] = [policy["groups"][-1], *policy["groups"][:-1]]
    changed = tmp_path / "policy.json"
    write_json(changed, policy)
    result = panel.select_dev_panel(setup.runtime, setup.reload, changed, 384)
    assert result["cases"][0]["selection"]["group"] == "generative_models"
    assert result["policy"]["sha256"] == file_sha256(changed)
    assert result["policy"]["identity"] != select(setup)["policy"]["identity"]


@pytest.mark.parametrize(
    "mutation", [{"max_examples": True}, {"max_reference_tokens": 0}, {"seed": ""}, {"groups": []}]
)
def test_invalid_policy_stops_selection(setup, tmp_path, mutation):
    policy = copy.deepcopy(read_json(POLICY))
    policy.update(mutation)
    changed = tmp_path / "policy.json"
    write_json(changed, policy)
    with pytest.raises(ValueError):
        panel.select_dev_panel(setup.runtime, setup.reload, changed, 384)
