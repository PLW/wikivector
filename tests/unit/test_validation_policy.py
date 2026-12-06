"""Operational validation choices retain honest evidence and legacy identities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wikivector.config import ConfigError, load_config
from wikivector.contracts import ArtifactRef
from wikivector.identity import sha256_text
from wikivector.selection.export import (
    ExportPublication,
    SelectionExportManifest,
    record_bytes,
    selection_export_key,
)
from wikivector.validation import (
    VALIDATION_CHECKS,
    WorkflowValidationEvidence,
    WorkflowValidationPolicy,
)
from wikivector.workflow_records import WorkflowManifest

ROOT = Path(__file__).resolve().parents[2]


def _legacy_manifest() -> WorkflowManifest:
    return WorkflowManifest.model_validate_json(
        (ROOT / "docs/phase5_cpu_workflow_manifest.json").read_bytes()
    )


def _v2_values(policy: WorkflowValidationPolicy) -> dict:
    legacy = _legacy_manifest()
    values = legacy.model_dump(exclude={"workflow_id"})
    values["schema_version"] = 2
    values["validation"] = WorkflowValidationEvidence.for_policy(policy)
    values["artifacts"] = (
        *legacy.artifacts,
        *(
            ArtifactRef(
                path=name,
                sha256="0" * 64,
                size_bytes=1,
                media_type="application/json",
            )
            for name in ("validation-policy.json", "validation.json")
        ),
    )
    if not policy.verify_export:
        values["export_verification"] = None
    if not policy.replay_selection:
        values["replay"] = None
    return values


@pytest.mark.parametrize("target", ["a10", "h100"])
def test_default_and_experimental_target_configs(target):
    default = load_config(ROOT / f"configs/{target}.yaml", environ={})
    experiment = load_config(ROOT / f"configs/{target}-experiment.yaml", environ={})
    assert default.validation == WorkflowValidationPolicy()
    assert experiment.validation == WorkflowValidationPolicy.experiment()
    assert default.hardware == experiment.hardware
    assert default.model == experiment.model
    assert default.runtime == experiment.runtime


@pytest.mark.parametrize("field", [*VALIDATION_CHECKS, "progress"])
@pytest.mark.parametrize("value", [0, 1, "true", "false", None, [], {}])
def test_validation_flags_accept_only_actual_booleans(field, value):
    with pytest.raises(ValueError):
        WorkflowValidationPolicy.model_validate({field: value})


def test_unknown_validation_key_fails():
    with pytest.raises(ValueError, match="Extra inputs"):
        WorkflowValidationPolicy.model_validate({"skip_everything": True})


def test_yaml_unknown_nested_validation_key_fails_before_work(tmp_path):
    for name in ("base.yaml", "a10.yaml"):
        (tmp_path / name).write_bytes((ROOT / "configs" / name).read_bytes())
    config = tmp_path / "experiment.yaml"
    config.write_text("extends: a10.yaml\nvalidation:\n  verfy_export: false\n")
    with pytest.raises(ConfigError):
        load_config(config, environ={})


def test_validation_policy_is_frozen_and_hashes_all_choices():
    policy = WorkflowValidationPolicy()
    with pytest.raises(ValueError, match="frozen"):
        policy.verify_export = False
    assert policy.policy_sha256 != WorkflowValidationPolicy.experiment().policy_sha256
    assert policy.policy_sha256 != WorkflowValidationPolicy(progress=False).policy_sha256


@pytest.mark.parametrize(
    "policy", [WorkflowValidationPolicy(), WorkflowValidationPolicy.experiment()]
)
def test_evidence_statuses_exactly_match_policy(policy):
    evidence = WorkflowValidationEvidence.for_policy(policy)
    assert evidence.policy_sha256 == policy.policy_sha256
    for name in VALIDATION_CHECKS:
        assert getattr(evidence, name) == ("passed" if getattr(policy, name) else "skipped")
    assert WorkflowValidationEvidence.model_validate_json(evidence.model_dump_json()) == evidence


@pytest.mark.parametrize("name", VALIDATION_CHECKS)
def test_evidence_cannot_claim_disabled_checks_passed(name):
    evidence = WorkflowValidationEvidence.for_policy(WorkflowValidationPolicy.experiment())
    values = evidence.model_dump()
    values[name] = "passed"
    with pytest.raises(ValueError, match="status differs"):
        WorkflowValidationEvidence.model_validate(values)


def test_evidence_policy_hash_cannot_be_forged():
    values = WorkflowValidationEvidence.for_policy(WorkflowValidationPolicy()).model_dump()
    values["policy_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="policy hash"):
        WorkflowValidationEvidence.model_validate(values)


def test_legacy_workflow_manifest_preserves_serialized_payload_and_identity():
    payload = json.loads((ROOT / "docs/phase5_cpu_workflow_manifest.json").read_bytes())
    manifest = WorkflowManifest.model_validate_json(json.dumps(payload))
    assert manifest.model_dump(mode="json") == payload
    assert manifest.schema_version == 1
    assert manifest.validation is None
    assert manifest.export_verification is not None
    assert manifest.replay is not None
    assert "validation" not in manifest.identity_payload()


@pytest.mark.parametrize("field", ["export_verification", "replay"])
def test_legacy_manifest_cannot_omit_required_verification(field):
    values = _legacy_manifest().model_dump(exclude={"workflow_id"})
    values[field] = None
    with pytest.raises(ValueError, match="v1 requires"):
        WorkflowManifest.create(**values)


def test_legacy_manifest_cannot_claim_new_validation_policy():
    values = _legacy_manifest().model_dump(exclude={"workflow_id"})
    values["validation"] = WorkflowValidationEvidence.for_policy(WorkflowValidationPolicy())
    with pytest.raises(ValueError, match="v1 cannot"):
        WorkflowManifest.create(**values)


@pytest.mark.parametrize(
    "policy", [WorkflowValidationPolicy(), WorkflowValidationPolicy.experiment()]
)
def test_v2_manifest_roundtrip_binds_policy_and_preserves_semantic_config(policy):
    manifest = WorkflowManifest.create(**_v2_values(policy))
    legacy = _legacy_manifest()
    assert manifest.schema_version == 2
    assert manifest.validation is not None
    assert manifest.validation.policy == policy
    assert manifest.configuration_sha256 == legacy.configuration_sha256
    assert manifest.configuration == legacy.configuration
    assert manifest.workflow_id != legacy.workflow_id
    assert (manifest.replay is not None) == policy.replay_selection
    assert (manifest.export_verification is not None) == policy.verify_export
    assert WorkflowManifest.model_validate_json(manifest.model_dump_json()) == manifest


@pytest.mark.parametrize("version", [True, False, 1.0, 2.0, "1", "2", 0, 3, None])
def test_workflow_version_remains_strict(version):
    values = _legacy_manifest().model_dump(exclude={"workflow_id"})
    values["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        WorkflowManifest.create(**values)


def test_v2_requires_explicit_validation_evidence():
    values = _v2_values(WorkflowValidationPolicy())
    values["validation"] = None
    with pytest.raises(ValueError, match="v2 requires"):
        WorkflowManifest.create(**values)


@pytest.mark.parametrize("field", ["export_verification", "replay"])
def test_v2_disabled_check_cannot_claim_verification(field):
    values = _v2_values(WorkflowValidationPolicy.experiment())
    values[field] = getattr(_legacy_manifest(), field)
    with pytest.raises(ValueError, match="differs from validation policy"):
        WorkflowManifest.create(**values)


@pytest.mark.parametrize("field", ["export_verification", "replay"])
def test_v2_enabled_check_requires_verification(field):
    values = _v2_values(WorkflowValidationPolicy())
    values[field] = None
    with pytest.raises(ValueError, match="differs from validation policy"):
        WorkflowManifest.create(**values)


@pytest.mark.parametrize("name", ["validation-policy.json", "validation.json"])
def test_v2_requires_policy_and_validation_artifact_references(name):
    values = _v2_values(WorkflowValidationPolicy.experiment())
    values["artifacts"] = tuple(item for item in values["artifacts"] if item.path != name)
    with pytest.raises(ValueError, match="complete declared artifact set"):
        WorkflowManifest.create(**values)


def test_v2_without_replay_cannot_claim_more_selected_members_than_corpus_rows():
    values = _v2_values(WorkflowValidationPolicy.experiment())
    values["publication"]["verification"]["vector_rows"] = 1
    with pytest.raises(ValueError, match="selection counts"):
        WorkflowManifest.create(**values)


@pytest.mark.parametrize("occurrences", [0, 53, 1002])
def test_v2_without_replay_rejects_impossible_export_occurrence_counts(occurrences):
    legacy = _legacy_manifest()
    assert legacy.selection.manifest.member_count == 54
    assert legacy.publication.verification.vector_rows == 1001
    export_values = legacy.selection.manifest.model_dump(exclude={"export_id"})
    export_values["occurrence_count"] = occurrences
    export = SelectionExportManifest.create(**export_values)
    raw = record_bytes(export)
    values = _v2_values(WorkflowValidationPolicy.experiment())
    values["selection"] = ExportPublication(
        manifest=export,
        artifact=ArtifactRef(
            path=selection_export_key(export),
            sha256=sha256_text(raw.decode("utf-8")),
            size_bytes=len(raw),
            media_type="application/json",
        ),
    )
    with pytest.raises(ValueError, match="selection counts"):
        WorkflowManifest.create(**values)
