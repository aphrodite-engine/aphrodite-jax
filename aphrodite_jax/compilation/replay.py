from dataclasses import dataclass

from aphrodite_jax.compilation.config import ReplayMode
from aphrodite_jax.compilation.runtime import ReplayDescriptor, RuntimeDescriptor


@dataclass(slots=True)
class ReplayEntry:
    descriptor: ReplayDescriptor
    hits: int = 0


class ReplayManager:
    """Tracks replayable execution shapes.

    JAX/XLA owns the actual command-buffer capture/replay. This manager gives
    the runtime an explicit place to key, inspect, and later extend replay
    state without leaking XLA details into model execution.
    """

    def __init__(self, mode: ReplayMode) -> None:
        if isinstance(mode, str):
            mode = ReplayMode(mode)
        self.mode = mode
        self.entries: dict[tuple[object, ...], ReplayEntry] = {}

    @property
    def enabled(self) -> bool:
        return self.mode != ReplayMode.NONE

    def record(self, runtime: RuntimeDescriptor) -> ReplayDescriptor:
        descriptor = ReplayDescriptor(
            runtime=runtime,
            backend=self.mode.value,
            enabled=self.enabled,
        )
        key = runtime.as_static_key()
        entry = self.entries.get(key)
        if entry is None:
            self.entries[key] = ReplayEntry(descriptor=descriptor, hits=1)
        else:
            entry.hits += 1
        return descriptor

    def clear(self) -> None:
        self.entries.clear()
