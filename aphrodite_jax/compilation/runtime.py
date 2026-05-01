from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimeDescriptor:
    """Stable descriptor for a compiled inference runtime shape."""

    phase: str
    batch_size: int
    token_count: int
    kv_len: int | None = None
    max_tokens: int | None = None
    greedy: bool | None = None

    @property
    def cache_scope(self) -> str:
        return self.phase

    def as_static_key(self) -> tuple[object, ...]:
        return (
            self.phase,
            self.batch_size,
            self.token_count,
            self.kv_len,
            self.max_tokens,
            self.greedy,
        )


@dataclass(frozen=True, slots=True)
class ReplayDescriptor:
    """Descriptor for replayable GPU command submission."""

    runtime: RuntimeDescriptor
    backend: str
    enabled: bool

