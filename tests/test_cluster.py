"""Tests for apantias.runtime.cluster."""

import logging
import socket
from pathlib import Path

import pytest

from apantias.runtime.cluster import get_node_name, init, resolve_worker_memory, warn_small_cluster


def test_resolve_worker_memory_no_reduction() -> None:
    """When RAM is plentiful the requested core count is preserved."""
    cores, per_worker = resolve_worker_memory(
        cores=4,
        ram_mb=65536,
        min_worker_memory_mb=4096,
    )
    assert cores == 4
    assert per_worker == 14745  # 65536 * 0.9 / 4


def test_resolve_worker_memory_reduces_workers() -> None:
    """Too many cores for the RAM -> reduce workers to meet the memory floor."""
    cores, per_worker = resolve_worker_memory(
        cores=38,
        ram_mb=144400,
        min_worker_memory_mb=4096,
    )
    # 144400 * 0.9 / 38 == 3420, which is below the 4096 floor.
    # Available RAM allows floor, so workers are reduced.
    assert cores == 31
    assert per_worker >= 4096


def test_resolve_worker_memory_cannot_meet_minimum() -> None:
    """If total RAM is below the floor, keep the requested cores and cap at 256 MB."""
    cores, per_worker = resolve_worker_memory(
        cores=4,
        ram_mb=1024,
        min_worker_memory_mb=4096,
    )
    assert cores == 4
    assert per_worker == 256  # 1024 * 0.9 / 4 would be 230; capped at 256 MB


def test_resolve_worker_memory_disabled_floor() -> None:
    """A floor of 256 MB disables the reduction logic."""
    cores, per_worker = resolve_worker_memory(
        cores=38,
        ram_mb=144400,
        min_worker_memory_mb=256,
    )
    assert cores == 38
    assert per_worker == 3420


def test_resolve_worker_memory_single_core() -> None:
    """A single core always yields one worker with the full 90% share."""
    cores, per_worker = resolve_worker_memory(cores=1, ram_mb=65536, min_worker_memory_mb=4096)
    assert cores == 1
    assert per_worker == int(65536 * 0.9)


def test_resolve_worker_memory_exact_floor_not_reduced() -> None:
    """Per-worker share exactly equal to the floor must not trigger a reduction."""
    # 40960 * 0.9 / 9 == 4096 exactly.
    cores, per_worker = resolve_worker_memory(cores=9, ram_mb=40960, min_worker_memory_mb=4096)
    assert cores == 9
    assert per_worker == 4096


def test_resolve_worker_memory_just_below_floor_reduces() -> None:
    """A share just under the floor (with RAM to spare) drops the worker count."""
    # 40950 * 0.9 / 9 == 4095 -> below the 4096 floor.
    cores, per_worker = resolve_worker_memory(cores=9, ram_mb=40950, min_worker_memory_mb=4096)
    assert cores == 8
    assert per_worker >= 4096


def test_get_node_name_from_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURMD_NODENAME", "node-42")
    assert get_node_name() == "node-42"


def test_get_node_name_falls_back_to_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    assert get_node_name() == socket.gethostname()


def test_warn_small_cluster_only_warns_below_recommendation(caplog: pytest.LogCaptureFixture) -> None:
    """Fewer than the recommended workers logs a warning; >= recommended stays quiet."""
    with caplog.at_level(logging.WARNING, logger="apantias.runtime.cluster"):
        warn_small_cluster(1)
        warn_small_cluster(3)
        warn_small_cluster(4)
    assert len(caplog.records) == 2
    assert "1 Dask worker" in caplog.messages[0]
    assert "3 Dask worker" in caplog.messages[1]


def test_init_allows_small_clusters(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """cluster.init() starts a small cluster (with a warning) instead of refusing.

    (2 cores, 4096 MB) previously raised RuntimeError: 2 workers < the old
    hard 4-worker gate. Small allocations must run, just slowly.
    """
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (2, 4096))
    client, cluster = init(tmp_path / "dask_temp", dashboard=False, use_nanny=False)
    try:
        n_workers = len(client.scheduler_info()["workers"])  # type: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        assert n_workers == 2
    finally:
        client.close()  # type: ignore[reportUnknownMemberType]
        cluster.close()  # type: ignore[reportUnknownMemberType]
