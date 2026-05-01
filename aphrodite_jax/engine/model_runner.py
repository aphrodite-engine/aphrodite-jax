import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from aphrodite_jax.compilation.env import configure_compilation_environment
from aphrodite_jax.compilation.manager import JaxCompilerManager
from aphrodite_jax.compilation.planner import AttentionPlan, ShapePlanner
from aphrodite_jax.compilation.replay import ReplayManager
from aphrodite_jax.compilation.runtime import RuntimeDescriptor
from aphrodite_jax.config import Config
from aphrodite_jax.engine.sequence import Sequence
from aphrodite_jax.models.qwen3 import KVCache, Qwen3ForCausalLM
from aphrodite_jax.nn.attention import AttentionMetadata
from aphrodite_jax.utils.loader import load_weights


@dataclass(slots=True)
class RunnerOutput:
    token_ids: list[int]


class ModelRunner:
    def __init__(self, config: Config):
        self.config = config
        assert config.compilation_config is not None
        configure_compilation_environment(config.compilation_config)
        self.compiler = JaxCompilerManager(config.compilation_config)
        self.replay = ReplayManager(config.compilation_config.replay_mode)
        self.shape_planner = ShapePlanner(
            max_model_len=config.max_model_len,
            prefill_buckets=config.compilation_config.prefill_buckets,
            decode_bucket_size=config.compilation_config.decode_bucket_size,
            decode_min_bucket=config.compilation_config.decode_min_bucket,
        )
        self.block_size = config.kvcache_block_size
        archs = getattr(config.hf_config, "architectures", []) or []
        if (
            "Qwen3ForCausalLM" not in archs
            and getattr(config.hf_config, "model_type", None) != "qwen3"
        ):
            raise NotImplementedError(
                f"only Qwen3ForCausalLM is supported, got architectures={archs}"
            )

        params = load_weights(config.model, config.dtype)
        self.model = Qwen3ForCausalLM(config.hf_config, params, self.block_size)
        self.config.num_kvcache_blocks = self._choose_num_kv_blocks()
        self.kv_cache: KVCache | None = None
        self.single_k_cache, self.single_v_cache = self.model.empty_contiguous_kv_cache(
            config.max_model_len, config.dtype
        )
        self._single_prefill = self.compiler.compile_callable(
            "single_prefill",
            self._single_prefill_impl,
            static_argnames=("greedy",),
            donate_argnums=(1, 2),
        )
        self._single_prefill_ref = self.compiler.compile_callable(
            "single_prefill_ref",
            self._single_prefill_ref_impl,
            static_argnames=("greedy",),
        )
        self._single_decode = self.compiler.compile_callable(
            "single_decode",
            self._single_decode_impl,
            static_argnames=("kv_len", "attention_plan"),
            donate_argnums=(2, 3),
        )
        self._single_decode_loop = self.compiler.compile_callable(
            "single_decode_loop",
            self._single_decode_loop_impl,
            static_argnames=("max_tokens", "kv_len", "greedy", "attention_plan"),
            donate_argnums=(2, 3),
        )
        self._single_greedy_decode_loop = self.compiler.compile_callable(
            "single_greedy_decode_loop",
            self._single_greedy_decode_scan_impl,
            static_argnames=("max_tokens", "kv_len", "attention_plan"),
            donate_argnums=(2, 3),
        )
        self._single_greedy_decode_loop_ref = self.compiler.compile_callable(
            "single_greedy_decode_loop_ref",
            self._single_greedy_decode_ref_scan_impl,
            static_argnames=("max_tokens", "kv_len", "attention_plan"),
        )
        self.rng = jax.random.key(0)

    def release_prefill_executables(self) -> int:
        return self.compiler.evict_by_scope("prefill")

    def clear_replay_state(self) -> None:
        self.replay.clear()

    def _record_prefill_runtime(self, token_count: int, *, greedy: bool) -> None:
        self.replay.record(
            RuntimeDescriptor(
                phase="prefill",
                batch_size=1,
                token_count=token_count,
                greedy=greedy,
            )
        )

    def _record_decode_runtime(
        self,
        *,
        kv_len: int,
        max_tokens: int,
        greedy: bool,
    ) -> None:
        self.replay.record(
            RuntimeDescriptor(
                phase="decode",
                batch_size=1,
                token_count=1,
                kv_len=kv_len,
                max_tokens=max_tokens,
                greedy=greedy,
            )
        )

    def _choose_num_kv_blocks(self) -> int:
        if self.config.num_kvcache_blocks > 0:
            return self.config.num_kvcache_blocks
        blocks_per_seq = math.ceil(self.config.max_model_len / self.block_size)
        active_seq_budget = min(self.config.max_num_seqs, 16)
        return max(16, blocks_per_seq * active_seq_budget)

    def _block_tables(self, seqs: list[Sequence]) -> jax.Array:
        max_len = max(len(seq.block_table) for seq in seqs)
        tables = [
            seq.block_table + [0] * (max_len - len(seq.block_table)) for seq in seqs
        ]
        return jnp.asarray(np.array(tables, dtype=np.int32))

    def _prepare_prefill(
        self, seqs: list[Sequence]
    ) -> tuple[jax.Array, jax.Array, AttentionMetadata]:
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]

        for seq in seqs:
            start = seq.num_cached_tokens
            end = start + seq.num_scheduled_tokens
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seq.num_scheduled_tokens)
            cu_seqlens_k.append(end)
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for block_idx in range(start_block, end_block):
                slot_start = seq.block_table[block_idx] * self.block_size
                if block_idx == start_block:
                    slot_start += start % self.block_size
                if block_idx != end_block - 1:
                    slot_end = (
                        seq.block_table[block_idx] * self.block_size + self.block_size
                    )
                else:
                    slot_end = (
                        seq.block_table[block_idx] * self.block_size
                        + end
                        - block_idx * self.block_size
                    )
                slot_mapping.extend(range(slot_start, slot_end))

        metadata = AttentionMetadata(
            is_prefill=True,
            slot_mapping=jnp.asarray(np.array(slot_mapping, dtype=np.int32)),
            block_tables=self._block_tables(seqs),
            cu_seqlens_q=jnp.asarray(np.array(cu_seqlens_q, dtype=np.int32)),
            cu_seqlens_k=jnp.asarray(np.array(cu_seqlens_k, dtype=np.int32)),
        )
        return (
            jnp.asarray(np.array(input_ids, dtype=np.int32)),
            jnp.asarray(np.array(positions, dtype=np.int32)),
            metadata,
        )

    def _prepare_decode(
        self, seqs: list[Sequence]
    ) -> tuple[jax.Array, jax.Array, AttentionMetadata]:
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            pos = len(seq) - 1
            positions.append(pos)
            context_lens.append(len(seq))
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )

        metadata = AttentionMetadata(
            is_prefill=False,
            slot_mapping=jnp.asarray(np.array(slot_mapping, dtype=np.int32)),
            block_tables=self._block_tables(seqs),
            context_lens=jnp.asarray(np.array(context_lens, dtype=np.int32)),
        )
        return (
            jnp.asarray(np.array(input_ids, dtype=np.int32)),
            jnp.asarray(np.array(positions, dtype=np.int32)),
            metadata,
        )

    def _sample(self, logits: jax.Array, temperatures: jax.Array) -> list[int]:
        self.rng, sample_key = jax.random.split(self.rng)
        scaled = logits.astype(jnp.float32) / temperatures[:, None]
        token_ids = jax.random.categorical(sample_key, scaled, axis=-1)
        return [int(x) for x in np.asarray(token_ids)]

    def run(self, seqs: list[Sequence], is_prefill: bool) -> RunnerOutput:
        if self.kv_cache is None:
            self.kv_cache = self.model.empty_kv_cache(
                self.config.num_kvcache_blocks, self.config.dtype
            )
        input_ids, positions, metadata = (
            self._prepare_prefill(seqs) if is_prefill else self._prepare_decode(seqs)
        )
        hidden_states, self.kv_cache = self.model(
            input_ids, positions, self.kv_cache, metadata
        )
        if is_prefill:
            assert metadata.cu_seqlens_q is not None
            last_indices = np.asarray(metadata.cu_seqlens_q[1:]) - 1
            hidden_states = hidden_states[jnp.asarray(last_indices)]
        logits = self.model.compute_logits(hidden_states)
        temperatures = jnp.asarray(
            np.array([seq.temperature for seq in seqs], dtype=np.float32)
        )
        return RunnerOutput(self._sample(logits, temperatures))

    def _sample_one(
        self,
        logits: jax.Array,
        temperature: jax.Array,
        rng: jax.Array,
        *,
        greedy: bool,
    ) -> jax.Array:
        if greedy:
            return jnp.argmax(logits.astype(jnp.float32), axis=-1).astype(jnp.int32)
        return jax.random.categorical(
            rng, logits.astype(jnp.float32) / temperature, axis=-1
        ).astype(jnp.int32)

    def _single_prefill_impl(
        self,
        input_ids: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        temperature: jax.Array,
        rng: jax.Array,
        *,
        greedy: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        positions = jnp.arange(input_ids.shape[0], dtype=jnp.int32)
        hidden_states, k_cache, v_cache = self.model.single_request_forward(
            input_ids,
            positions,
            k_cache,
            v_cache,
            is_prefill=True,
        )
        if greedy:
            token = self.model.compute_greedy_token(hidden_states[-1])
        else:
            logits = self.model.compute_logits(hidden_states[-1])
            token = self._sample_one(logits, temperature, rng, greedy=False)
        return token, k_cache, v_cache

    def _single_prefill_ref_impl(
        self,
        input_ids: jax.Array,
        k_refs: tuple[jax.Ref, ...],
        v_refs: tuple[jax.Ref, ...],
        temperature: jax.Array,
        rng: jax.Array,
        *,
        greedy: bool,
    ) -> jax.Array:
        positions = jnp.arange(input_ids.shape[0], dtype=jnp.int32)
        hidden_states = self.model.single_request_prefill_ref(
            input_ids,
            positions,
            k_refs,
            v_refs,
        )
        if greedy:
            return self.model.compute_greedy_token(hidden_states[-1])
        logits = self.model.compute_logits(hidden_states[-1])
        return self._sample_one(logits, temperature, rng, greedy=False)

    def _single_decode_impl(
        self,
        token: jax.Array,
        position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        temperature: jax.Array,
        rng: jax.Array,
        *,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        input_ids = token.reshape(1)
        positions = position.reshape(1)
        hidden_states, k_cache, v_cache = self.model.single_request_forward(
            input_ids,
            positions,
            k_cache,
            v_cache,
            is_prefill=False,
            kv_len=kv_len,
            attention_plan=attention_plan,
        )
        logits = self.model.compute_logits(hidden_states[0])
        next_token = self._sample_one(logits, temperature, rng, greedy=False)
        return next_token, k_cache, v_cache

    def _single_decode_step(
        self,
        token: jax.Array,
        position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        temperature: jax.Array,
        rng: jax.Array,
        *,
        kv_len: int,
        greedy: bool,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        input_ids = token.reshape(1)
        positions = position.reshape(1)
        hidden_states, k_cache, v_cache = self.model.single_request_forward(
            input_ids,
            positions,
            k_cache,
            v_cache,
            is_prefill=False,
            kv_len=kv_len,
            attention_plan=attention_plan,
        )
        logits = self.model.compute_logits(hidden_states[0])
        rng, step_key = jax.random.split(rng)
        next_token = self._sample_one(logits, temperature, step_key, greedy=greedy)
        return next_token, k_cache, v_cache, rng

    def _single_greedy_decode_step(
        self,
        token: jax.Array,
        position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        *,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        input_ids = token.reshape(1)
        positions = position.reshape(1)
        hidden_states, k_cache, v_cache = self.model.single_request_forward(
            input_ids,
            positions,
            k_cache,
            v_cache,
            is_prefill=False,
            kv_len=kv_len,
            attention_plan=attention_plan,
        )
        next_token = self.model.compute_greedy_token(hidden_states[0])
        return next_token, k_cache, v_cache

    def _single_greedy_decode_ref_step(
        self,
        token: jax.Array,
        position: jax.Array,
        k_refs: tuple[jax.Ref, ...],
        v_refs: tuple[jax.Ref, ...],
        *,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> jax.Array:
        input_ids = token.reshape(1)
        positions = position.reshape(1)
        hidden_states = self.model.single_request_decode_ref(
            input_ids,
            positions,
            k_refs,
            v_refs,
            kv_len=kv_len,
            attention_plan=attention_plan,
        )
        return self.model.compute_greedy_token(hidden_states[0])

    def _single_decode_loop_impl(
        self,
        token: jax.Array,
        start_position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        temperature: jax.Array,
        rng: jax.Array,
        *,
        max_tokens: int,
        kv_len: int,
        greedy: bool,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def cond(carry):
            i, *_ = carry
            return i < max_tokens

        def body(carry):
            i, token, k_cache, v_cache, rng, tokens = carry
            position = start_position + i
            token, k_cache, v_cache, rng = self._single_decode_step(
                token,
                position,
                k_cache,
                v_cache,
                temperature,
                rng,
                kv_len=kv_len,
                greedy=greedy,
                attention_plan=attention_plan,
            )
            tokens = tokens.at[i].set(token)
            return i + 1, token, k_cache, v_cache, rng, tokens

        tokens = jnp.zeros((max_tokens,), dtype=jnp.int32)
        _, _, k_cache, v_cache, _, tokens = jax.lax.while_loop(
            cond,
            body,
            (jnp.asarray(0, dtype=jnp.int32), token, k_cache, v_cache, rng, tokens),
        )
        return tokens, k_cache, v_cache

    def _single_greedy_decode_loop_impl(
        self,
        token: jax.Array,
        start_position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        *,
        max_tokens: int,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def cond(carry):
            i, *_ = carry
            return i < max_tokens

        def body(carry):
            i, token, k_cache, v_cache, tokens = carry
            position = start_position + i
            token, k_cache, v_cache = self._single_greedy_decode_step(
                token,
                position,
                k_cache,
                v_cache,
                kv_len=kv_len,
                attention_plan=attention_plan,
            )
            tokens = tokens.at[i].set(token)
            return i + 1, token, k_cache, v_cache, tokens

        tokens = jnp.zeros((max_tokens,), dtype=jnp.int32)
        _, _, k_cache, v_cache, tokens = jax.lax.while_loop(
            cond,
            body,
            (jnp.asarray(0, dtype=jnp.int32), token, k_cache, v_cache, tokens),
        )
        return tokens, k_cache, v_cache

    def _single_greedy_decode_scan_impl(
        self,
        token: jax.Array,
        start_position: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        *,
        max_tokens: int,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def body(carry, i):
            token, k_cache, v_cache = carry
            position = start_position + i
            token, k_cache, v_cache = self._single_greedy_decode_step(
                token,
                position,
                k_cache,
                v_cache,
                kv_len=kv_len,
                attention_plan=attention_plan,
            )
            return (token, k_cache, v_cache), token

        (_, k_cache, v_cache), tokens = jax.lax.scan(
            body,
            (token, k_cache, v_cache),
            jnp.arange(max_tokens, dtype=jnp.int32),
        )
        return tokens, k_cache, v_cache

    def _single_greedy_decode_ref_scan_impl(
        self,
        token: jax.Array,
        start_position: jax.Array,
        k_refs: tuple[jax.Ref, ...],
        v_refs: tuple[jax.Ref, ...],
        *,
        max_tokens: int,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> jax.Array:
        def body(token, i):
            position = start_position + i
            token = self._single_greedy_decode_ref_step(
                token,
                position,
                k_refs,
                v_refs,
                kv_len=kv_len,
                attention_plan=attention_plan,
            )
            return token, token

        _, tokens = jax.lax.scan(
            body,
            token,
            jnp.arange(max_tokens, dtype=jnp.int32),
        )
        return tokens

    def _to_kv_refs(
        self,
        k_cache: tuple[jax.Array, ...],
        v_cache: tuple[jax.Array, ...],
    ) -> tuple[tuple[jax.Ref, ...], tuple[jax.Ref, ...]]:
        return (
            tuple(jax.new_ref(layer_cache) for layer_cache in k_cache),
            tuple(jax.new_ref(layer_cache) for layer_cache in v_cache),
        )

    def _empty_kv_refs(self) -> tuple[tuple[jax.Ref, ...], tuple[jax.Ref, ...]]:
        shape = (
            self.model.num_kv_heads,
            self.config.max_model_len,
            self.model.head_dim,
        )
        k_cache = tuple(
            jax.new_ref(jnp.zeros(shape, dtype=self.config.dtype))
            for _ in range(self.model.num_layers)
        )
        v_cache = tuple(
            jax.new_ref(jnp.zeros(shape, dtype=self.config.dtype))
            for _ in range(self.model.num_layers)
        )
        return k_cache, v_cache

    def generate_single_token_ids(
        self,
        prompt_token_ids: list[int],
        *,
        max_tokens: int,
        temperature: float,
        eos_token_id: int | None,
        ignore_eos: bool,
    ) -> list[int]:
        if not prompt_token_ids:
            raise ValueError("prompt must contain at least one token")
        if len(prompt_token_ids) >= self.config.max_model_len:
            raise ValueError("prompt length must be smaller than max_model_len")

        max_new_tokens = min(
            max_tokens, self.config.max_model_len - len(prompt_token_ids)
        )
        if max_new_tokens <= 0:
            return []

        k_cache = self.single_k_cache
        v_cache = self.single_v_cache
        temperature_arr = jnp.asarray(temperature, dtype=jnp.float32)
        greedy = temperature <= 1e-10
        input_ids = jnp.asarray(np.array(prompt_token_ids, dtype=np.int32))

        self.rng, step_key = jax.random.split(self.rng)
        token, k_cache, v_cache = self._single_prefill(
            input_ids,
            k_cache,
            v_cache,
            temperature_arr,
            step_key,
            greedy=greedy,
        )
        token.block_until_ready()
        self._record_prefill_runtime(len(prompt_token_ids), greedy=greedy)

        output_ids = [int(np.asarray(token))]
        if (
            not ignore_eos
            and eos_token_id is not None
            and output_ids[-1] == eos_token_id
        ):
            self.single_k_cache = k_cache
            self.single_v_cache = v_cache
            return output_ids

        decode_tokens = max_new_tokens - 1
        if decode_tokens:
            start_position = jnp.asarray(len(prompt_token_ids), dtype=jnp.int32)
            final_position = len(prompt_token_ids) + decode_tokens - 1
            required_kv_len = final_position + 1
            kv_len = self.shape_planner.decode_kv_bucket(required_kv_len)
            attention_plan = self.shape_planner.attention_plan(kv_len)
            self.release_prefill_executables()
            self._record_decode_runtime(
                kv_len=kv_len,
                max_tokens=decode_tokens,
                greedy=greedy,
            )
            if greedy:
                tokens, k_cache, v_cache = self._single_greedy_decode_loop(
                    token,
                    start_position,
                    k_cache,
                    v_cache,
                    max_tokens=decode_tokens,
                    kv_len=kv_len,
                    attention_plan=attention_plan,
                )
            else:
                self.rng, step_key = jax.random.split(self.rng)
                tokens, k_cache, v_cache = self._single_decode_loop(
                    token,
                    start_position,
                    k_cache,
                    v_cache,
                    temperature_arr,
                    step_key,
                    max_tokens=decode_tokens,
                    kv_len=kv_len,
                    greedy=greedy,
                    attention_plan=attention_plan,
                )
            tokens.block_until_ready()
            output_ids.extend(int(x) for x in np.asarray(tokens))
            if (
                not ignore_eos
                and eos_token_id is not None
                and eos_token_id in output_ids
            ):
                output_ids = output_ids[: output_ids.index(eos_token_id) + 1]

        self.single_k_cache = k_cache
        self.single_v_cache = v_cache
        return output_ids
