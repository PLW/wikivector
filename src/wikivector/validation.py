"""Explicit operational checks for bounded experimental workflows.

These switches control repeated reads and qualification passes. They never
change embedding, filtering, selection membership, or immutable publication
contracts. Disabled checks have explicit ``skipped`` evidence.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from wikivector.contracts import Record, Sha256
from wikivector.identity import config_hash

VALIDATION_CHECKS = (
    "repeat_release_verification",
    "repeat_selection_input_verification",
    "verify_export",
    "replay_selection",
    "final_workflow_audit",
)
ValidationStatus = Literal["passed", "skipped"]


class WorkflowValidationPolicy(Record):
    """Strict booleans; omitting this section retains all independent checks."""

    repeat_release_verification: bool = True
    repeat_selection_input_verification: bool = True
    verify_export: bool = True
    replay_selection: bool = True
    final_workflow_audit: bool = True
    progress: bool = True

    @property
    def policy_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))

    @classmethod
    def experiment(cls) -> Self:
        """Retain mandatory integrity checks and omit repeated qualification."""
        return cls(
            repeat_release_verification=False,
            repeat_selection_input_verification=False,
            verify_export=False,
            replay_selection=False,
            final_workflow_audit=False,
        )


class WorkflowValidationEvidence(Record):
    """Evidence for a completed operation, never an assertion about future work.

    Publish this only after every enabled check succeeds. A caller can construct
    a provisional record in memory to drive its final audit, but must not commit
    it before that audit succeeds. A full export round-trip remains mandatory
    even when the extra ``verify_export`` read is disabled, as do release
    publication verification and exhaustive selection.
    """

    policy: WorkflowValidationPolicy
    policy_sha256: Sha256
    repeat_release_verification: ValidationStatus
    repeat_selection_input_verification: ValidationStatus
    verify_export: ValidationStatus
    replay_selection: ValidationStatus
    final_workflow_audit: ValidationStatus
    mandatory_checks: Literal[
        "schemas-identities-alignment-checksums-publication-and-exhaustive-selection"
    ] = "schemas-identities-alignment-checksums-publication-and-exhaustive-selection"

    @classmethod
    def for_policy(cls, policy: WorkflowValidationPolicy) -> Self:
        """Prepare evidence that may be published only after enabled checks pass."""
        return cls.model_validate(
            {
                "policy": policy,
                "policy_sha256": policy.policy_sha256,
                **{
                    name: "passed" if getattr(policy, name) else "skipped"
                    for name in VALIDATION_CHECKS
                },
            }
        )

    @model_validator(mode="after")
    def consistent_policy(self) -> Self:
        if self.policy_sha256 != self.policy.policy_sha256:
            raise ValueError("validation policy hash differs from its policy")
        for name in VALIDATION_CHECKS:
            expected = "passed" if getattr(self.policy, name) else "skipped"
            if getattr(self, name) != expected:
                raise ValueError(f"validation status differs from the policy: {name}")
        return self
