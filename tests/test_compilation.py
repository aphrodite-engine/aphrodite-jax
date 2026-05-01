import os

import jax
import jax.numpy as jnp
import pytest

from aphrodite_jax.compilation.config import CompilationConfig, CompilationMode
from aphrodite_jax.compilation.env import configure_compilation_environment
from aphrodite_jax.compilation.manager import JaxCompilerManager
from aphrodite_jax.compilation.planner import ShapePlanner
from aphrodite_jax.compilation.replay import ReplayManager
from aphrodite_jax.compilation.telemetry import DeviceMemorySnapshot, format_bytes
from aphrodite_jax.compilation.runtime import RuntimeDescriptor


def test_shape_planner_decode_buckets_and_attention_policy():
    planner = ShapePlanner(
        max_model_len=32768,
        prefill_buckets=(256, 512, 1024),
        decode_bucket_size=1024,
        decode_min_bucket=1024,
    )

    assert planner.prefill_bucket(100) == 256
    assert planner.prefill_bucket(900) == 1024
    assert planner.decode_kv_bucket(1) == 1024
    assert planner.decode_kv_bucket(1025) == 2048
    assert planner.decode_kv_bucket(40000) == 32768

    assert planner.attention_plan(4096).k_splits == 64
    assert planner.attention_plan(8192).page_size == 8
    assert planner.attention_plan(16384).k_splits == 32
    assert planner.attention_plan(32768).pages_per_compute_block == 4


def test_shape_planner_attention_plan_satisfies_pallas_constraints():
    planner = ShapePlanner(
        max_model_len=32768,
        prefill_buckets=(256, 512, 1024),
        decode_bucket_size=1024,
        decode_min_bucket=1024,
    )

    for kv_len in range(1024, 32769, 1024):
        plan = planner.attention_plan(kv_len)
        pages = plan.kv_len // plan.page_size
        assert pages % plan.k_splits == 0
        assert (pages // plan.k_splits) % plan.pages_per_compute_block == 0


def test_compiler_manager_aot_compiles_static_argnames(tmp_path):
    config = CompilationConfig(
        mode=CompilationMode.AOT,
        cache_dir=str(tmp_path),
        enable_persistent_cache=False,
        enable_command_buffer=False,
    )
    manager = JaxCompilerManager(config)

    def add_scale(x, *, scale):
        return x + scale

    compiled = manager.compile_callable("add_scale", add_scale, static_argnames=("scale",))
    out = compiled(jnp.ones((2,), dtype=jnp.float32), scale=3)
    np_out = jax.device_get(out)

    assert np_out.tolist() == [4.0, 4.0]
    assert len(manager.compiled) == 1
    assert manager.compiled[0].name == "add_scale"


def test_compiler_manager_evicts_by_name(tmp_path):
    config = CompilationConfig(
        mode=CompilationMode.AOT,
        cache_dir=str(tmp_path),
        enable_persistent_cache=False,
        enable_command_buffer=False,
    )
    manager = JaxCompilerManager(config)

    def add_one(x):
        return x + 1

    compiled = manager.compile_callable("prefill_test", add_one)
    out = compiled(jnp.ones((2,), dtype=jnp.float32))
    assert jax.device_get(out).tolist() == [2.0, 2.0]
    assert len(manager.compiled) == 1

    assert manager.evict_by_scope("prefill") == 1
    assert len(manager.compiled) == 0
    assert compiled.executables == {}


def test_compiler_manager_resident_limit_evicts_lru(tmp_path):
    config = CompilationConfig(
        mode=CompilationMode.AOT,
        cache_dir=str(tmp_path),
        enable_persistent_cache=False,
        enable_command_buffer=False,
        max_resident_executables=1,
    )
    manager = JaxCompilerManager(config)

    def add_scale(x, *, scale):
        return x + scale

    compiled = manager.compile_callable("decode_test", add_scale, static_argnames=("scale",))
    assert jax.device_get(compiled(jnp.ones((2,), dtype=jnp.float32), scale=1)).tolist() == [2.0, 2.0]
    assert jax.device_get(compiled(jnp.ones((2,), dtype=jnp.float32), scale=2)).tolist() == [3.0, 3.0]

    assert len(manager.compiled) == 1
    assert len(compiled.executables) == 1


def test_replay_manager_tracks_runtime_descriptors():
    manager = ReplayManager(mode="xla_command_buffer")
    runtime = RuntimeDescriptor(
        phase="decode",
        batch_size=1,
        token_count=1,
        kv_len=4096,
        max_tokens=100,
        greedy=True,
    )

    descriptor = manager.record(runtime)
    manager.record(runtime)

    assert descriptor.enabled
    assert descriptor.backend == "xla_command_buffer"
    assert len(manager.entries) == 1
    assert next(iter(manager.entries.values())).hits == 2


def test_memory_snapshot_free_bytes_and_formatting():
    snapshot = DeviceMemorySnapshot(
        used_bytes=512 * 1024 * 1024,
        peak_bytes=768 * 1024 * 1024,
        limit_bytes=1024 * 1024 * 1024,
    )

    assert snapshot.free_bytes == 512 * 1024 * 1024
    assert format_bytes(snapshot.used_bytes) == "512.00 MiB"
    assert format_bytes(None) == "unknown"


def test_compilation_environment_sets_cache_and_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "")
    config = CompilationConfig(
        mode=CompilationMode.AOT,
        cache_dir=str(tmp_path),
        enable_persistent_cache=True,
        enable_command_buffer=True,
    )

    configure_compilation_environment(config)

    assert "--xla_gpu_enable_command_buffer=" in os.environ["XLA_FLAGS"]
    assert os.path.isdir(tmp_path)


def test_shape_planner_rejects_invalid_lengths():
    planner = ShapePlanner(
        max_model_len=4096,
        prefill_buckets=(256,),
        decode_bucket_size=1024,
        decode_min_bucket=1024,
    )
    with pytest.raises(ValueError):
        planner.prefill_bucket(0)
    with pytest.raises(ValueError):
        planner.decode_kv_bucket(0)
    with pytest.raises(ValueError):
        planner.attention_plan(0)
