import os
from dataclasses import dataclass, field
from enum import StrEnum


class CompilationMode(StrEnum):
    NONE = "none"
    JIT = "jit"
    AOT = "aot"


class ExecutableRetentionPolicy(StrEnum):
    KEEP = "keep"
    EVICT_PREFILL = "evict_prefill"
    EVICT_ALL = "evict_all"


class ReplayMode(StrEnum):
    NONE = "none"
    XLA_COMMAND_BUFFER = "xla_command_buffer"


def _default_cache_dir() -> str:
    return os.path.expanduser("~/.cache/aphrodite-jax/compile_cache")


@dataclass(slots=True)
class CompilationConfig:
    mode: CompilationMode = CompilationMode.AOT
    cache_dir: str = field(default_factory=_default_cache_dir)
    enable_persistent_cache: bool = True
    enable_xla_autotune_cache: bool = True
    enable_command_buffer: bool = True
    replay_mode: ReplayMode = ReplayMode.XLA_COMMAND_BUFFER
    executable_retention_policy: ExecutableRetentionPolicy = (
        ExecutableRetentionPolicy.EVICT_PREFILL
    )
    max_resident_executables: int | None = None
    dump_hlo: bool = False
    hlo_dump_dir: str | None = None
    prefill_buckets: tuple[int, ...] = (
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
    )
    decode_bucket_size: int = 1024
    decode_min_bucket: int = 1024

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = CompilationMode(self.mode)
        if isinstance(self.replay_mode, str):
            self.replay_mode = ReplayMode(self.replay_mode)
        if isinstance(self.executable_retention_policy, str):
            self.executable_retention_policy = ExecutableRetentionPolicy(
                self.executable_retention_policy
            )
        self.cache_dir = os.path.abspath(os.path.expanduser(self.cache_dir))
        if self.hlo_dump_dir is not None:
            self.hlo_dump_dir = os.path.abspath(os.path.expanduser(self.hlo_dump_dir))
        if self.replay_mode == ReplayMode.XLA_COMMAND_BUFFER:
            self.enable_command_buffer = True
        if self.decode_bucket_size <= 0:
            raise ValueError("decode_bucket_size must be positive")
        if self.decode_min_bucket <= 0:
            raise ValueError("decode_min_bucket must be positive")
        if (
            self.max_resident_executables is not None
            and self.max_resident_executables < 0
        ):
            raise ValueError("max_resident_executables must be non-negative")
        if any(size <= 0 for size in self.prefill_buckets):
            raise ValueError("prefill_buckets must contain positive sizes")

    @property
    def disabled(self) -> bool:
        return self.mode == CompilationMode.NONE
