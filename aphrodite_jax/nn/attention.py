from dataclasses import dataclass

import jax
import jax.numpy as jnp

from aphrodite_jax.nn.ops import softmax_attention


@dataclass(slots=True)
class AttentionMetadata:
    is_prefill: bool
    slot_mapping: jax.Array
    block_tables: jax.Array
    context_lens: jax.Array | None = None
    cu_seqlens_q: jax.Array | None = None
    cu_seqlens_k: jax.Array | None = None


class PureJaxPagedAttention:
    def __init__(self, block_size: int):
        self.block_size = block_size

    def update_cache(
        self,
        k_cache: jax.Array,
        v_cache: jax.Array,
        key: jax.Array,
        value: jax.Array,
        slot_mapping: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        valid = slot_mapping >= 0
        safe_slots = jnp.where(valid, slot_mapping, 0)
        k_cache = k_cache.at[safe_slots].set(jnp.where(valid[:, None, None], key, k_cache[safe_slots]))
        v_cache = v_cache.at[safe_slots].set(jnp.where(valid[:, None, None], value, v_cache[safe_slots]))
        return k_cache, v_cache

    def gather_kv(
        self,
        k_cache: jax.Array,
        v_cache: jax.Array,
        block_table: jax.Array,
        context_len: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        blocks_needed = (context_len + self.block_size - 1) // self.block_size
        block_ids = block_table[:blocks_needed]
        flat_indices = (block_ids[:, None] * self.block_size + jnp.arange(self.block_size)).reshape(-1)
        flat_indices = flat_indices[:context_len]
        positions = jnp.arange(context_len, dtype=jnp.int32)
        return k_cache[flat_indices], v_cache[flat_indices], positions

    def __call__(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        k_cache: jax.Array,
        v_cache: jax.Array,
        metadata: AttentionMetadata,
        *,
        scale: float,
        num_kv_groups: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k_cache, v_cache = self.update_cache(k_cache, v_cache, k, v, metadata.slot_mapping)
        outputs = []
        if metadata.is_prefill:
            assert metadata.cu_seqlens_q is not None
            assert metadata.cu_seqlens_k is not None
            for i in range(metadata.block_tables.shape[0]):
                q_start = int(metadata.cu_seqlens_q[i])
                q_end = int(metadata.cu_seqlens_q[i + 1])
                if q_end == q_start:
                    continue
                context_len = int(metadata.cu_seqlens_k[i + 1])
                seq_k, seq_v, key_positions = self.gather_kv(
                    k_cache, v_cache, metadata.block_tables[i], context_len
                )
                seq_q = q[q_start:q_end]
                if num_kv_groups != 1:
                    seq_k = jnp.repeat(seq_k, num_kv_groups, axis=1)
                    seq_v = jnp.repeat(seq_v, num_kv_groups, axis=1)
                q_positions = jnp.arange(context_len - (q_end - q_start), context_len, dtype=jnp.int32)
                outputs.append(
                    softmax_attention(
                        seq_q,
                        seq_k,
                        seq_v,
                        scale=scale,
                        causal=True,
                        query_positions=q_positions,
                        key_positions=key_positions,
                    )
                )
            return jnp.concatenate(outputs, axis=0), k_cache, v_cache

        assert metadata.context_lens is not None
        for i in range(q.shape[0]):
            context_len = int(metadata.context_lens[i])
            seq_k, seq_v, key_positions = self.gather_kv(k_cache, v_cache, metadata.block_tables[i], context_len)
            if num_kv_groups != 1:
                seq_k = jnp.repeat(seq_k, num_kv_groups, axis=1)
                seq_v = jnp.repeat(seq_v, num_kv_groups, axis=1)
            outputs.append(
                softmax_attention(
                    q[i : i + 1],
                    seq_k,
                    seq_v,
                    scale=scale,
                    causal=True,
                    query_positions=jnp.array([context_len - 1], dtype=jnp.int32),
                    key_positions=key_positions,
                )
            )
        return jnp.concatenate(outputs, axis=0), k_cache, v_cache
