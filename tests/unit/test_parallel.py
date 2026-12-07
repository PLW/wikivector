"""CPU preparation limits respect the resources actually assigned to the process."""

from __future__ import annotations

from pathlib import Path

import pytest

from wikivector import parallel


@pytest.mark.parametrize(
    ("affinity", "quota", "expected"),
    [
        (30, "max 100000", 30),
        (8, "400000 100000", 4),
        (2, "400000 100000", 2),
        (16, "150000 100000", 2),
        (16, "25000 100000", 1),
        (8, "invalid quota", 8),
        (8, "100000 0", 8),
    ],
)
def test_available_cpus_combines_affinity_and_cgroup_quota(
    monkeypatch: pytest.MonkeyPatch, affinity: int, quota: str, expected: int
) -> None:
    monkeypatch.setattr(parallel.os, "sched_getaffinity", lambda _: set(range(affinity)))

    def read_quota(path: Path, *args, **kwargs) -> str:
        assert path == Path("/sys/fs/cgroup/cpu.max")
        return quota

    monkeypatch.setattr(Path, "read_text", read_quota)
    assert parallel.available_cpus() == expected


@pytest.mark.parametrize("cpu_count", [None, 1, 8])
@pytest.mark.parametrize("affinity_absent", [False, True])
def test_available_cpus_falls_back_without_affinity_or_cgroup_v2(
    monkeypatch: pytest.MonkeyPatch, cpu_count: int | None, affinity_absent: bool
) -> None:
    def unavailable(*args, **kwargs):
        raise OSError("resource information is unavailable")

    if affinity_absent:
        monkeypatch.delattr(parallel.os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(parallel.os, "sched_getaffinity", unavailable)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: cpu_count)
    monkeypatch.setattr(Path, "read_text", unavailable)
    assert parallel.available_cpus() == (cpu_count or 1)


@pytest.mark.parametrize(("available", "expected"), [(1, 1), (2, 1), (3, 1), (30, 28)])
def test_auto_workers_reserve_two_cpus_without_disabling_preparation(
    monkeypatch: pytest.MonkeyPatch, available: int, expected: int
) -> None:
    monkeypatch.setattr(parallel, "available_cpus", lambda: available)
    assert parallel.resolve_cpu_workers("auto") == expected


@pytest.mark.parametrize(("value", "expected"), [(1, 1), (8, 8), ("2", 2), ("008", 8)])
def test_explicit_worker_counts_are_operator_overrides(
    monkeypatch: pytest.MonkeyPatch, value: int | str, expected: int
) -> None:
    monkeypatch.setattr(parallel, "available_cpus", lambda: 1)
    assert parallel.resolve_cpu_workers(value) == expected


@pytest.mark.parametrize(
    "value", [0, -1, True, False, 1.0, None, "", "AUTO", "3.0", "-1", " 2", "2 ", "１２"]
)
def test_invalid_worker_flags_fail_explicitly(value: object) -> None:
    with pytest.raises(ValueError, match="cpu-workers"):
        parallel.resolve_cpu_workers(value)  # type: ignore[arg-type]


def test_prefetch_defaults_to_twice_workers_and_can_intentionally_limit_concurrency() -> None:
    assert parallel.resolve_prefetch(8, None) == 16
    assert parallel.resolve_prefetch(8, 1) == 1
    assert parallel.resolve_prefetch(8, 32) == 32


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "2", "auto"])
def test_invalid_prefetch_flags_fail_explicitly(value: object) -> None:
    with pytest.raises(ValueError, match="cpu-prefetch"):
        parallel.resolve_prefetch(2, value)  # type: ignore[arg-type]
