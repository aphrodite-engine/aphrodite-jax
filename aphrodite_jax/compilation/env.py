import os

from aphrodite_jax.compilation.config import CompilationConfig


def _append_xla_flag(flag: str) -> None:
    flags = os.environ.get("XLA_FLAGS", "")
    if flag not in flags:
        os.environ["XLA_FLAGS"] = f"{flags} {flag}".strip()


def configure_compilation_environment(config: CompilationConfig) -> None:
    """Configure process-wide JAX/XLA compiler knobs.

    This must be called before the first expensive compilation. XLA flag parsing
    is jaxlib-version dependent, so failures are intentionally left to JAX/XLA
    instead of being hidden here.
    """
    if config.enable_command_buffer:
        _append_xla_flag("--xla_gpu_enable_command_buffer=")

    import jax

    if config.enable_persistent_cache:
        os.makedirs(config.cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", config.cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        if config.enable_xla_autotune_cache:
            jax.config.update(
                "jax_persistent_cache_enable_xla_caches",
                "xla_gpu_per_fusion_autotune_cache_dir",
            )
