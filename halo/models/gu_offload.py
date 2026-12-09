"""Async pinned-CPU offload and double-buffered forward/backward staging for MLP ``[gate | up]`` activations. Reuses
two fixed GPU staging buffers for both forward D2H and backward H2D prefetch so PCIe transfers overlap decoder GEMMs
with zero ``record_stream`` allocator fragmentation and strict host/cgroup RAM caps."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_HOST_RAM_FRACTION = 0.45
_HOST_RESERVE_BYTES = 8 * (1024**3)
_NUM_STAGING_SLOTS = 2


def uses_gu_offload() -> bool:
    return env_flag("HALO_GU_OFFLOAD", True)


def available_host_memory_bytes() -> int:
    """Usable host RAM in bytes: minimum of ``/proc/meminfo`` ``MemAvailable`` and the active cgroup memory limit."""
    avail = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    avail = int(parts[1]) * 1024
                break
    # Respect cgroup v2 or v1 container limits (e.g. Docker / Modal containers on large hosts).
    for limit_path, usage_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        if limit_path.exists() and usage_path.exists():
            try:
                raw_limit = limit_path.read_text().strip()
                if raw_limit != "max":
                    limit = int(raw_limit)
                    usage = int(usage_path.read_text().strip())
                    if 0 < limit < (1 << 60):
                        cg_avail = max(0, limit - usage)
                        avail = min(avail, cg_avail) if avail > 0 else cg_avail
            except (OSError, ValueError):
                pass
            break
    return max(0, avail - _HOST_RESERVE_BYTES)


class GuOffloadManager:
    """Zero-fragmentation double-buffered async D2H/H2D manager for MLP ``gate_up`` tensors on one CUDA device."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._d2h_stream = torch.cuda.Stream(device=device)
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._cpu_buffers: dict[int, torch.Tensor] = {}
        self._d2h_events: dict[int, torch.cuda.Event] = {}
        self._staging_bufs: list[torch.Tensor] = []
        self._d2h_slot_events: list[torch.cuda.Event | None] = [None] * _NUM_STAGING_SLOTS
        self._staging_free_events: list[torch.cuda.Event | None] = [None] * _NUM_STAGING_SLOTS
        self._prefetched: dict[int, tuple[int, torch.cuda.Event]] = {}
        self._offloaded_order: list[int] = []
        self._shape_key: tuple[tuple[int, ...], torch.dtype] | None = None
        self._d2h_next_slot = 0
        self._h2d_next_slot = 0

    def reset_step(self, offloaded_layers: list[int]) -> None:
        """Prepare per-step tracking for the sorted list of layer indices whose ``gu`` will offload."""
        self._offloaded_order = sorted(offloaded_layers)
        self._d2h_events.clear()
        self._prefetched.clear()
        self._d2h_next_slot = 0
        self._h2d_next_slot = 0

    def _ensure_buffers(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        key = (shape, dtype)
        if self._shape_key == key:
            return
        self._cpu_buffers.clear()
        self._staging_bufs = [torch.empty(shape, dtype=dtype, device=self._device) for _ in range(_NUM_STAGING_SLOTS)]
        self._d2h_slot_events = [None] * _NUM_STAGING_SLOTS
        self._staging_free_events = [None] * _NUM_STAGING_SLOTS
        self._shape_key = key

    def acquire_d2h_buf(self, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, int]:
        """Return a reusable GPU staging buffer ``(buf, slot)`` once its previous D2H/backward use has completed."""
        self._ensure_buffers(shape, dtype)
        slot = self._d2h_next_slot
        self._d2h_next_slot = (slot + 1) % _NUM_STAGING_SLOTS
        compute_stream = torch.cuda.current_stream(self._device)
        d2h_ev = self._d2h_slot_events[slot]
        if d2h_ev is not None:
            compute_stream.wait_event(d2h_ev)
        free_ev = self._staging_free_events[slot]
        if free_ev is not None:
            compute_stream.wait_event(free_ev)
        return self._staging_bufs[slot], slot

    def offload_slot(self, layer_idx: int, slot: int) -> None:
        """Queue async D2H copy of staging ``slot`` on ``_d2h_stream`` with zero new GPU allocations."""
        gu = self._staging_bufs[slot]
        cpu_buf = self._cpu_buffers.get(layer_idx)
        if cpu_buf is None:
            cpu_buf = torch.empty(gu.shape, dtype=gu.dtype, pin_memory=True)
            self._cpu_buffers[layer_idx] = cpu_buf
        compute_stream = torch.cuda.current_stream(self._device)
        ready = torch.cuda.Event()
        ready.record(compute_stream)
        with torch.cuda.stream(self._d2h_stream):
            self._d2h_stream.wait_event(ready)
            cpu_buf.copy_(gu, non_blocking=True)
            done = torch.cuda.Event()
            done.record(self._d2h_stream)
        self._d2h_slot_events[slot] = done
        self._d2h_events[layer_idx] = done

    def _start_prefetch(self, layer_idx: int) -> None:
        if layer_idx in self._prefetched or layer_idx not in self._d2h_events:
            return
        slot = self._h2d_next_slot
        self._h2d_next_slot = (slot + 1) % _NUM_STAGING_SLOTS
        buf = self._staging_bufs[slot]
        free_ev = self._staging_free_events[slot]
        d2h_slot_ev = self._d2h_slot_events[slot]
        d2h_ev = self._d2h_events[layer_idx]
        with torch.cuda.stream(self._h2d_stream):
            if free_ev is not None:
                self._h2d_stream.wait_event(free_ev)
            if d2h_slot_ev is not None:
                self._h2d_stream.wait_event(d2h_slot_ev)
            self._h2d_stream.wait_event(d2h_ev)
            buf.copy_(self._cpu_buffers[layer_idx], non_blocking=True)
            h2d_done = torch.cuda.Event()
            h2d_done.record(self._h2d_stream)
        self._prefetched[layer_idx] = (slot, h2d_done)

    def prefetch_before(self, current_layer_idx: int) -> None:
        """During layer ``current_layer_idx``'s backward, prefetch the highest offloaded layer below it."""
        for idx in reversed(self._offloaded_order):
            if idx < current_layer_idx:
                self._start_prefetch(idx)
                return

    def acquire(self, layer_idx: int) -> tuple[torch.Tensor, int]:
        """Return ``(gu_gpu, slot)`` synchronized onto the current compute stream."""
        if layer_idx not in self._prefetched:
            self._start_prefetch(layer_idx)
        slot, h2d_done = self._prefetched.pop(layer_idx)
        compute_stream = torch.cuda.current_stream(self._device)
        compute_stream.wait_event(h2d_done)
        return self._staging_bufs[slot], slot

    def release(self, slot: int) -> None:
        """Mark staging ``slot`` reusable once the current compute stream finishes reading/writing it."""
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self._device))
        self._staging_free_events[slot] = done

    def max_offloadable_layers(self, gu_bytes: int, total_layers: int) -> int:
        if not uses_gu_offload() or gu_bytes <= 0:
            return 0
        avail = available_host_memory_bytes()
        usable = int(avail * _HOST_RAM_FRACTION)
        return min(total_layers, usable // gu_bytes)
