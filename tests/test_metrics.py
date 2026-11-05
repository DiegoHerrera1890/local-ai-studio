"""Telemetry adapter test: reads the real machine (RAM always, VRAM if present)."""

from __future__ import annotations

from lais.adapters.sys_metrics import SystemMetrics


def test_snapshot_reports_real_ram() -> None:
    m = SystemMetrics()
    try:
        snap = m.snapshot()
    finally:
        m.close()
    assert snap.total_ram_gib > 0
    assert 0 <= snap.free_ram_gib <= snap.total_ram_gib
    # usable = free minus headroom, never negative.
    assert snap.usable_ram_gib >= 0
    # If a GPU is present, VRAM numbers must be coherent.
    if snap.has_gpu:
        assert snap.total_vram_gib > 0
        assert 0 <= snap.free_vram_gib <= snap.total_vram_gib
