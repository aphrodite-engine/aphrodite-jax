import argparse
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np

from aphrodite_jax import LLM
from aphrodite_jax.compilation.config import CompilationConfig, CompilationMode
from aphrodite_jax.compilation.telemetry import device_memory_snapshot, format_bytes


DEFAULT_PREFILL_LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
DEFAULT_DECODE_CONTEXTS = (0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32512)
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def _parse_int_list(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _token_ids(length: int, vocab_size: int) -> jax.Array:
    ids = (np.arange(length, dtype=np.int32) * 997 + 101) % vocab_size
    return jnp.asarray(ids, dtype=jnp.int32)


def _fresh_cache(llm: LLM):
    return llm.model_runner.model.empty_contiguous_kv_cache(
        llm.config.max_model_len,
        llm.config.dtype,
    )


def _time_prefill(llm: LLM, length: int) -> float:
    jax.clear_caches()
    gc.collect()
    runner = llm.model_runner
    vocab_size = int(getattr(llm.config.hf_config, "vocab_size", 151936))
    input_ids = _token_ids(length, vocab_size)
    temperature = jnp.asarray(0.0, dtype=jnp.float32)
    rng = jax.random.key(0)

    k_cache, v_cache = _fresh_cache(llm)
    token, k_cache, v_cache = runner._single_prefill(  # noqa: SLF001
        input_ids,
        k_cache,
        v_cache,
        temperature,
        rng,
        greedy=True,
    )
    token.block_until_ready()
    jax.clear_caches()
    gc.collect()

    start = time.perf_counter()
    token, k_cache, v_cache = runner._single_prefill(  # noqa: SLF001
        input_ids,
        k_cache,
        v_cache,
        temperature,
        rng,
        greedy=True,
    )
    token.block_until_ready()
    elapsed = time.perf_counter() - start
    runner.release_prefill_executables()
    jax.clear_caches()
    gc.collect()
    return elapsed


def _time_decode(llm: LLM, context: int, decode_tokens: int) -> float:
    jax.clear_caches()
    gc.collect()
    runner = llm.model_runner
    vocab_size = int(getattr(llm.config.hf_config, "vocab_size", 151936))
    prompt_len = max(1, context)
    input_ids = _token_ids(prompt_len, vocab_size)
    temperature = jnp.asarray(0.0, dtype=jnp.float32)
    rng = jax.random.key(0)
    start_position = jnp.asarray(0 if context == 0 else prompt_len, dtype=jnp.int32)
    required_kv_len = decode_tokens if context == 0 else prompt_len + decode_tokens
    kv_len = runner.shape_planner.decode_kv_bucket(required_kv_len)
    attention_plan = runner.shape_planner.attention_plan(kv_len)

    k_cache, v_cache = _fresh_cache(llm)
    token, k_cache, v_cache = runner._single_prefill(  # noqa: SLF001
        input_ids,
        k_cache,
        v_cache,
        temperature,
        rng,
        greedy=True,
    )
    token.block_until_ready()
    runner.release_prefill_executables()
    jax.clear_caches()
    gc.collect()
    tokens, k_cache, v_cache = runner._single_greedy_decode_loop(  # noqa: SLF001
        token,
        start_position,
        k_cache,
        v_cache,
        max_tokens=decode_tokens,
        kv_len=kv_len,
        attention_plan=attention_plan,
    )
    tokens.block_until_ready()
    gc.collect()

    start = time.perf_counter()
    tokens, k_cache, v_cache = runner._single_greedy_decode_loop(  # noqa: SLF001
        tokens[-1],
        start_position + decode_tokens,
        k_cache,
        v_cache,
        max_tokens=decode_tokens,
        kv_len=kv_len,
        attention_plan=attention_plan,
    )
    tokens.block_until_ready()
    return time.perf_counter() - start


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Aphrodite-JAX perf benchmark.")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face model ID or local model path.",
    )
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--decode-tokens", type=int, default=100)
    parser.add_argument("--prefill-lengths", type=_parse_int_list, default=DEFAULT_PREFILL_LENGTHS)
    parser.add_argument("--decode-contexts", type=_parse_int_list, default=DEFAULT_DECODE_CONTEXTS)
    parser.add_argument("--enforce-eager", action="store_true", help="Disable AOT compilation manager.")
    parser.add_argument("--disable-command-buffer", action="store_true")
    parser.add_argument("--show-compiler-summary", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    compilation_config = CompilationConfig(
        mode=CompilationMode.NONE if args.enforce_eager else CompilationMode.AOT,
        enable_command_buffer=not args.disable_command_buffer,
    )
    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        compilation_config=compilation_config,
    )

    print(f" -- Model: {args.model}")
    print(f" -- Chunk size: {args.chunk_size}")
    print()
    print("Prefill:")
    for length in args.prefill_lengths:
        if length > llm.config.max_model_len:
            continue
        elapsed = _time_prefill(llm, length)
        print(f"Length {length:7d}: {length / elapsed:10.2f} tokens/s", flush=True)

    print()
    print("Generation")
    for context in args.decode_contexts:
        if max(1, context) + args.decode_tokens > llm.config.max_model_len:
            continue
        try:
            elapsed = _time_decode(llm, context, args.decode_tokens)
        except jax.errors.JaxRuntimeError as exc:
            print(f"Context {context:7d}: {'failed':>10} ({exc.__class__.__name__})", flush=True)
            continue
        print(f"Context {context:7d}: {args.decode_tokens / elapsed:10.2f} tokens/s", flush=True)

    if args.show_compiler_summary:
        memory = device_memory_snapshot()
        summary = llm.model_runner.compiler.summary()
        print()
        print("Compiler:")
        print(f"Resident executables: {summary['resident_executables']}")
        print(f"Retention policy: {summary['retention_policy']}")
        print(f"Replay mode: {summary['replay_mode']}")
        print(f"Device memory: {format_bytes(memory.used_bytes)} used / {format_bytes(memory.limit_bytes)} limit")


if __name__ == "__main__":
    main()
