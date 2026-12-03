"""Tests for apantias.runtime.resources."""

from types import SimpleNamespace

import pytest

from apantias.runtime import resources
from apantias.runtime.resources import _parse_slurm_mem, get_resources  # pyright: ignore

_SLURM_KEYS = (
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
)


def _clear_slurm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _SLURM_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_parse_slurm_mem() -> None:
    assert _parse_slurm_mem("1024") == 1024
    assert _parse_slurm_mem("2G") == 2048
    assert _parse_slurm_mem("512M") == 512
    assert _parse_slurm_mem("1024K") == 1
    assert _parse_slurm_mem("") is None
    assert _parse_slurm_mem("abc") is None


def test_get_resources_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "2048")
    cpus, mem = get_resources()
    assert cpus == 4
    assert mem == 2048


def test_get_resources_mem_per_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    cpus, mem = get_resources()
    assert cpus == 2
    assert mem == 2048


def test_get_resources_invalid_mem_per_node_falls_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unparseable SLURM_MEM_PER_NODE must fall back to SLURM_MEM_PER_CPU."""
    _clear_slurm_env(monkeypatch)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "abc")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    cpus, mem = get_resources()
    assert cpus == 2
    assert mem == 2048


def test_get_resources_cgroup_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without SLURM, the cgroup limit is used for memory."""
    _clear_slurm_env(monkeypatch)
    monkeypatch.setattr(resources, "_get_cgroup_memory_limit", lambda: 8192)
    _, mem = get_resources()
    assert mem == 8192


def test_get_resources_psutil_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without SLURM or a cgroup limit, total system RAM is used."""
    _clear_slurm_env(monkeypatch)
    monkeypatch.setattr(resources, "_get_cgroup_memory_limit", lambda: None)
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(total=16 * 1024**3))
    _, mem = get_resources()
    assert mem == 16 * 1024
