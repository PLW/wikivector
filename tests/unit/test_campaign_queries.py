from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from wikivector.campaign_queries import bind_query, load_prepared_bank, prepare_query_bank
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError
from wikivector.identity import sha256_text
from wikivector.storage.base import ArtifactConflictError, IntegrityError


def write_bank(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("phrase_id", "group_id", "text"))
        writer.writerows(rows)
    return path


def fake_encoder(texts: list[str], *, policy: InputPolicy | None = None) -> PreparedFakeEncoder:
    return PreparedFakeEncoder(
        EmbeddingInputBuilder(CodepointTokenizer(), policy),
        {text: tuple(float(j == i % 3) for j in range(3)) for i, text in enumerate(texts)},
    )


@pytest.fixture
def prepared(tmp_path: Path):
    rows = [
        ("attention", "architecture", "Self-attention"),
        ("convolution", "architecture", "Convolution kernels"),
        ("entropy", "mathematics", "Shannon entropy"),
    ]
    bank = write_bank(tmp_path / "bank.csv", rows)
    encoder = fake_encoder([row[2] for row in rows])
    output = tmp_path / "prepared"
    manifest = prepare_query_bank(bank, output, encoder=encoder)
    return bank, encoder, output, manifest


def test_real_forty_row_bank_is_preserved_and_encoded_independently(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[2] / "docs/modern-ai-query-bank-v1.csv"
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    encoder = fake_encoder([row["text"] for row in rows])
    output = tmp_path / "prepared"
    manifest = prepare_query_bank(source, output, encoder=encoder)
    loaded, vectors = load_prepared_bank(output)
    assert loaded == manifest
    assert encoder.encoded_rows == 40
    assert [p.text for p in loaded.phrases] == [row["text"] for row in rows]
    assert loaded.phrase_ids == tuple(row["phrase_id"] for row in rows)
    assert list(Counter(p.group_id for p in loaded.phrases).values()) == [8, 5, 8, 4, 7, 3, 5]
    assert (output / loaded.bank.path).read_bytes() == source.read_bytes()
    assert vectors.shape == (40, 3)
    assert vectors.dtype == np.float32
    assert not vectors.flags.writeable
    assert all(p.text_sha256 == sha256_text(p.text) for p in loaded.phrases)
    assert all(p.rendered_sha256 == sha256_text("query: " + p.text) for p in loaded.phrases)
    assert "threshold" not in json.dumps(loaded.model_dump(mode="json"))
    assert loaded.bank_id.startswith("query-bank:v1:")
    assert loaded.prepared_id.startswith("prepared-query-bank:v1:")


def test_completed_preparation_verifies_and_reuses_without_encoding(prepared, monkeypatch):
    bank, encoder, output, manifest = prepared

    def forbidden(*args, **kwargs):
        raise AssertionError("an identical completed preparation must not encode again")

    monkeypatch.setattr(encoder, "encode_prepared", forbidden)
    assert prepare_query_bank(bank, output, encoder=encoder) == manifest


def test_same_ids_with_changed_text_cannot_reuse_vectors(prepared):
    bank, encoder, output, _ = prepared
    changed = bank.read_text().replace("Self-attention", "Different attention text")
    bank.write_text(changed)
    with pytest.raises(ArtifactConflictError, match="different query bank"):
        prepare_query_bank(bank, output, encoder=encoder)
    assert encoder.calls == 1


@pytest.mark.parametrize(
    "payload", ["query-bank.csv", "query-vectors.npy", "query-vector-ids.json"]
)
def test_load_rejects_corrupted_payload_bytes(prepared, payload):
    _, _, output, _ = prepared
    target = output / payload
    target.chmod(0o644)
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 1
    target.write_bytes(raw)
    with pytest.raises(IntegrityError, match="SHA-256"):
        load_prepared_bank(output)


def replace_payload_and_reference(output: Path, payload: str, value: object) -> None:
    target = output / payload
    raw = (json.dumps(value) + "\n").encode()
    target.chmod(0o644)
    target.write_bytes(raw)
    manifest = output / "manifest.json"
    data = json.loads(manifest.read_text())
    data["vector_ids"]["sha256"] = hashlib.sha256(raw).hexdigest()
    data["vector_ids"]["size_bytes"] = len(raw)
    manifest.chmod(0o644)
    manifest.write_text(json.dumps(data))


def test_load_rejects_reordered_vector_ids_even_with_updated_byte_reference(prepared):
    _, _, output, _ = prepared
    ids = json.loads((output / "query-vector-ids.json").read_text())
    ids["phrase_ids"].reverse()
    replace_payload_and_reference(output, "query-vector-ids.json", ids)
    with pytest.raises(IntegrityError, match="row order"):
        load_prepared_bank(output)


def test_load_rejects_manifest_text_rebinding_even_when_text_hashes_agree(prepared):
    _, _, output, _ = prepared
    path = output / "manifest.json"
    data = json.loads(path.read_text())
    data["phrases"][0]["text"] = "new text"
    data["phrases"][0]["text_sha256"] = sha256_text("new text")
    data["phrases"][0]["rendered_sha256"] = sha256_text("query: new text")
    path.chmod(0o644)
    path.write_text(json.dumps(data))
    with pytest.raises(IntegrityError, match="text/group/order"):
        load_prepared_bank(output)


@pytest.mark.parametrize(
    "raw",
    [
        b"text,phrase_id,group_id\nx,a,g\n",
        b"phrase_id,group_id,text\n",
        b"phrase_id,group_id,text\na,g,x\na,g,y\n",
        b"phrase_id,group_id,text\na,g,\n",
        b"phrase_id,group_id,text\na,g,x,extra\n",
        b"phrase_id,group_id,text\na,g,\xff\n",
        b"phrase_id,group_id,text\n" + b"\n".join(f"q{i},g,x".encode() for i in range(257)),
    ],
)
def test_invalid_bank_fails_before_inference_or_output(tmp_path: Path, raw: bytes) -> None:
    bank = tmp_path / "bad.csv"
    bank.write_bytes(raw)
    encoder = fake_encoder(["x", "y"])
    output = tmp_path / "prepared"
    with pytest.raises(ValueError):
        prepare_query_bank(bank, output, encoder=encoder)
    assert encoder.calls == 0
    assert not output.exists()


def test_overlong_query_is_rejected_before_encoding(tmp_path: Path) -> None:
    text = "q" * 505
    bank = write_bank(tmp_path / "bank.csv", [("long", "group", text)])
    encoder = fake_encoder([text])
    with pytest.raises(InputTooLongError):
        prepare_query_bank(bank, tmp_path / "prepared", encoder=encoder)
    assert encoder.calls == 0
    assert not (tmp_path / "prepared").exists()


def test_malformed_quoted_csv_is_a_clear_input_error_before_inference(tmp_path: Path) -> None:
    bank = tmp_path / "malformed.csv"
    bank.write_text('phrase_id,group_id,text\nq,g,"unterminated query\n')
    encoder = fake_encoder(["unterminated query"])
    with pytest.raises(ValueError, match="malformed query bank CSV"):
        prepare_query_bank(bank, tmp_path / "prepared", encoder=encoder)
    assert encoder.calls == 0
    assert not (tmp_path / "prepared").exists()


def test_bad_encoder_vectors_do_not_publish_a_bundle(tmp_path: Path) -> None:
    bank = write_bank(tmp_path / "bank.csv", [("q", "g", "a query")])
    encoder = fake_encoder(["a query"])
    encoder.vectors_by_content["a query"] = (2.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="L2-normalized"):
        prepare_query_bank(bank, tmp_path / "prepared", encoder=encoder)
    assert not (tmp_path / "prepared").exists()


def test_incomplete_output_is_never_overwritten(tmp_path: Path) -> None:
    bank = write_bank(tmp_path / "bank.csv", [("q", "g", "a query")])
    output = tmp_path / "prepared"
    output.mkdir()
    marker = output / "partial"
    marker.write_text("retain this")
    encoder = fake_encoder(["a query"])
    with pytest.raises(ArtifactConflictError, match="incomplete"):
        prepare_query_bank(bank, output, encoder=encoder)
    assert encoder.calls == 0
    assert marker.read_text() == "retain this"


def test_bind_common_threshold_does_not_change_prepared_artifacts(prepared):
    _, encoder, output, manifest = prepared
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    query = bind_query(manifest, threshold=0.73)
    assert query.query_id == manifest.bank_id
    assert query.embedding == manifest.embedding
    assert [p.threshold for p in query.phrases] == [0.73] * 3
    assert tuple(p.phrase_id for p in query.phrases) == manifest.phrase_ids
    assert query.combination == "any" and query.score_comparison == "gte"
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}
    assert encoder.calls == 1


def test_threshold_precedence_is_phrase_then_group_then_default(prepared, tmp_path: Path):
    _, _, _, manifest = prepared
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps(
            {
                "default": 0.6,
                "groups": {"architecture": 0.7},
                "phrases": {"attention": 0.8},
            }
        )
    )
    query = bind_query(manifest, thresholds=path)
    assert [p.threshold for p in query.phrases] == [0.8, 0.7, 0.6]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.1, 1.1, True, "0.7"])
def test_invalid_common_thresholds_are_rejected(prepared, value):
    with pytest.raises(ValueError):
        bind_query(prepared[3], threshold=value)


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"default":0.7,"groups":{"typo":0.8}}',
        '{"default":0.7,"phrases":{"typo":0.8}}',
        '{"groups":{"architecture":0.7}}',
        '{"default":0.7,"unrecognized":0.8}',
        '{"default":null,"groups":{"architecture":0.7,"mathematics":0.7}}',
        '{"default":0.7,"phrases":{"attention":true}}',
        '{"default":0.7,"groups":{"architecture":1.1}}',
        '{"default":NaN}',
        '{"default":0.7,"default":0.8}',
        '{"groups":{"architecture":0.7,"architecture":0.8}}',
    ],
)
def test_invalid_threshold_overrides_are_not_silently_ignored(prepared, tmp_path: Path, raw):
    path = tmp_path / "thresholds.json"
    path.write_text(raw)
    with pytest.raises(ValueError):
        bind_query(prepared[3], thresholds=path)


def test_exactly_one_threshold_source_is_required(prepared, tmp_path: Path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"default":0.7}')
    with pytest.raises(ValueError, match="exactly one"):
        bind_query(prepared[3])
    with pytest.raises(ValueError, match="exactly one"):
        bind_query(prepared[3], threshold=0.7, thresholds=path)
