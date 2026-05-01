from dataclasses import dataclass
from typing import Any

import jax


@dataclass(frozen=True, slots=True)
class DeviceMemorySnapshot:
    used_bytes: int | None
    peak_bytes: int | None
    limit_bytes: int | None

    @property
    def free_bytes(self) -> int | None:
        if self.limit_bytes is None or self.used_bytes is None:
            return None
        return max(0, self.limit_bytes - self.used_bytes)


def _stat_as_int(stats: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = stats.get(name)
        if value is not None:
            return int(value)
    return None


def device_memory_snapshot(device: jax.Device | None = None) -> DeviceMemorySnapshot:
    """Return allocator memory stats when supported by the active JAX backend."""
    if device is None:
        device = jax.devices()[0]
    try:
        stats = device.memory_stats()
    except Exception:
        stats = None
    if not stats:
        return DeviceMemorySnapshot(None, None, None)
    return DeviceMemorySnapshot(
        used_bytes=_stat_as_int(stats, "bytes_in_use", "bytes_in_use_user"),
        peak_bytes=_stat_as_int(stats, "peak_bytes_in_use", "peak_bytes_in_use_user"),
        limit_bytes=_stat_as_int(stats, "bytes_limit", "bytes_reserved"),
    )


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    units = ("B", "KiB", "MiB", "GiB")
    scaled = float(value)
    unit = units[0]
    for unit in units:
        if abs(scaled) < 1024.0 or unit == units[-1]:
            break
        scaled /= 1024.0
    return f"{scaled:.2f} {unit}"

