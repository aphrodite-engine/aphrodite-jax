import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from aphrodite_jax.compilation.planner import AttentionPlan
from aphrodite_jax.nn.attention import AttentionMetadata, PureJaxPagedAttention
from aphrodite_jax.nn.ops import linear, linear_transposed, rms_norm_with_residual, silu
from aphrodite_jax.nn.pallas_attention import (
    pallas_paged_decode_attention,
    pallas_vocab_argmax,
)
from aphrodite_jax.nn.rotary import apply_rotary_emb, build_rope_cache
from aphrodite_jax.utils.loader import get_param


@dataclass(slots=True)
class KVCache:
    k: list[jax.Array]
    v: list[jax.Array]


class Qwen3ForCausalLM:
    def __init__(self, config, params: dict[str, jax.Array], block_size: int):
        self.config = config
        self.params = params
        self.block_size = block_size
        self.num_layers = config.num_hidden_layers
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rms_norm_eps = config.rms_norm_eps
        self.rope_theta = getattr(config, "rope_theta", 1000000)
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict):
            self.rope_theta = rope_scaling.get("rope_theta", self.rope_theta)
        self.attention_backend = PureJaxPagedAttention(block_size)
        self.tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
        self.rope_cache = jnp.asarray(
            build_rope_cache(
                self.head_dim,
                config.max_position_embeddings,
                self.rope_theta,
                str(next(iter(params.values())).dtype),
            )
        )
        self.transposed_linear_params = {
            name: value.T
            for name, value in params.items()
            if name.endswith(".weight")
            and value.ndim == 2
            and (
                name.endswith(".qkv_proj.weight")
                or name.endswith(".o_proj.weight")
                or name.endswith(".gate_up_proj.weight")
                or name.endswith(".down_proj.weight")
                or name == "model.embed_tokens.weight"
                or name == "lm_head.weight"
            )
        }
        for name in self.transposed_linear_params:
            # Keep embedding in original layout for token lookup. All other
            # transposed linear weights are consumed only through _linear_param.
            if name != "model.embed_tokens.weight":
                params.pop(name, None)

    def empty_kv_cache(self, num_blocks: int, dtype: jnp.dtype) -> KVCache:
        total_slots = num_blocks * self.block_size
        shape = (total_slots, self.num_kv_heads, self.head_dim)
        return KVCache(
            k=[jnp.zeros(shape, dtype=dtype) for _ in range(self.num_layers)],
            v=[jnp.zeros(shape, dtype=dtype) for _ in range(self.num_layers)],
        )

    def empty_contiguous_kv_cache(self, max_model_len: int, dtype: jnp.dtype) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        shape = (self.num_layers, self.num_kv_heads, max_model_len, self.head_dim)
        k_cache = tuple(jnp.zeros(shape[1:], dtype=dtype) for _ in range(self.num_layers))
        v_cache = tuple(jnp.zeros(shape[1:], dtype=dtype) for _ in range(self.num_layers))
        return k_cache, v_cache

    def _param(self, name: str) -> jax.Array:
        return get_param(self.params, name)

    def _linear_param(self, name: str) -> jax.Array:
        return get_param(self.transposed_linear_params, name)

    def embed(self, input_ids: jax.Array) -> jax.Array:
        weight = self._param("model.embed_tokens.weight")
        return weight[input_ids]

    def _rms(self, name: str, x: jax.Array, residual: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        return rms_norm_with_residual(x, residual, self._param(name), self.rms_norm_eps)

    def _attention(
        self,
        layer_idx: int,
        hidden_states: jax.Array,
        positions: jax.Array,
        kv_cache: KVCache,
        metadata: AttentionMetadata,
        cos: jax.Array | None = None,
        sin: jax.Array | None = None,
    ) -> tuple[jax.Array, KVCache]:
        prefix = f"model.layers.{layer_idx}.self_attn"
        qkv = linear_transposed(
            hidden_states,
            self._linear_param(f"{prefix}.qkv_proj.weight"),
            self.params.get(f"{prefix}.qkv_proj.bias"),
        )
        q, k, v = jnp.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v = v.reshape(-1, self.num_kv_heads, self.head_dim)

        if not bool(getattr(self.config, "attention_bias", True)):
            q = self._rms(f"{prefix}.q_norm.weight", q)[0]
            k = self._rms(f"{prefix}.k_norm.weight", k)[0]

        if cos is None or sin is None:
            cos_sin = self.rope_cache[positions]
            cos, sin = jnp.split(cos_sin, 2, axis=-1)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        attn_out, new_k, new_v = self.attention_backend(
            q,
            k,
            v,
            kv_cache.k[layer_idx],
            kv_cache.v[layer_idx],
            metadata,
            scale=1.0 / math.sqrt(self.head_dim),
            num_kv_groups=self.num_kv_groups,
        )
        kv_cache.k[layer_idx] = new_k
        kv_cache.v[layer_idx] = new_v
        out = linear_transposed(attn_out.reshape(attn_out.shape[0], -1), self._linear_param(f"{prefix}.o_proj.weight"))
        return out, kv_cache

    def _attention_contiguous(
        self,
        layer_idx: int,
        hidden_states: jax.Array,
        positions: jax.Array,
        layer_k_cache: jax.Array,
        layer_v_cache: jax.Array,
        *,
        is_prefill: bool,
        kv_len: int | None = None,
        attention_plan: AttentionPlan | None = None,
        cos: jax.Array | None = None,
        sin: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        prefix = f"model.layers.{layer_idx}.self_attn"
        qkv = linear_transposed(
            hidden_states,
            self._linear_param(f"{prefix}.qkv_proj.weight"),
            self.params.get(f"{prefix}.qkv_proj.bias"),
        )
        q, k, v = jnp.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v = v.reshape(-1, self.num_kv_heads, self.head_dim)

        if not bool(getattr(self.config, "attention_bias", True)):
            q = self._rms(f"{prefix}.q_norm.weight", q)[0]
            k = self._rms(f"{prefix}.k_norm.weight", k)[0]

        if cos is None or sin is None:
            cos_sin = self.rope_cache[positions]
            cos, sin = jnp.split(cos_sin, 2, axis=-1)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)

        k_major = jnp.swapaxes(k, 0, 1)
        v_major = jnp.swapaxes(v, 0, 1)
        layer_k_cache = layer_k_cache.at[:, positions, :].set(k_major)
        layer_v_cache = layer_v_cache.at[:, positions, :].set(v_major)

        if is_prefill:
            attn_out = jax.nn.dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=1.0 / math.sqrt(self.head_dim),
                implementation="cudnn",
            )
        else:
            assert kv_len is not None
            sliced_k = layer_k_cache[:, :kv_len, :]
            sliced_v = layer_v_cache[:, :kv_len, :]
            scale = 1.0 / math.sqrt(self.head_dim)
            if kv_len >= 1024:
                assert attention_plan is not None
                page_size = attention_plan.page_size
                k_splits = attention_plan.k_splits
                pages_per_compute_block = attention_plan.pages_per_compute_block
                block_table = jnp.arange(kv_len // page_size, dtype=jnp.int32)
                length = positions[:1] + 1
                attn_out = pallas_paged_decode_attention(
                    q,
                    sliced_k.reshape(self.num_kv_heads, kv_len // page_size, page_size, self.head_dim),
                    sliced_v.reshape(self.num_kv_heads, kv_len // page_size, page_size, self.head_dim),
                    block_table,
                    length,
                    scale=scale,
                    q_heads_per_kv_head=self.num_kv_groups,
                    block_h=self.num_kv_groups,
                    k_splits=k_splits,
                    pages_per_compute_block=pages_per_compute_block,
                )
            else:
                mask = jnp.arange(kv_len, dtype=jnp.int32)[None, None, None, :] <= positions[0]
                attn_out = jax.nn.dot_product_attention(
                    q,
                    jnp.swapaxes(sliced_k, 0, 1),
                    jnp.swapaxes(sliced_v, 0, 1),
                    mask=mask,
                    is_causal=False,
                    scale=scale,
                )

        out = linear_transposed(attn_out.reshape(attn_out.shape[0], -1), self._linear_param(f"{prefix}.o_proj.weight"))
        return out, layer_k_cache, layer_v_cache

    def _attention_contiguous_ref(
        self,
        layer_idx: int,
        hidden_states: jax.Array,
        positions: jax.Array,
        layer_k_ref: jax.Ref,
        layer_v_ref: jax.Ref,
        *,
        kv_len: int,
        attention_plan: AttentionPlan,
        cos: jax.Array,
        sin: jax.Array,
    ) -> jax.Array:
        prefix = f"model.layers.{layer_idx}.self_attn"
        qkv = linear_transposed(
            hidden_states,
            self._linear_param(f"{prefix}.qkv_proj.weight"),
            self.params.get(f"{prefix}.qkv_proj.bias"),
        )
        q, k, v = jnp.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v = v.reshape(-1, self.num_kv_heads, self.head_dim)

        if not bool(getattr(self.config, "attention_bias", True)):
            q = self._rms(f"{prefix}.q_norm.weight", q)[0]
            k = self._rms(f"{prefix}.k_norm.weight", k)[0]

        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        layer_k_ref[:, positions, :] = jnp.swapaxes(k, 0, 1)
        layer_v_ref[:, positions, :] = jnp.swapaxes(v, 0, 1)

        sliced_k = layer_k_ref[:, :kv_len, :]
        sliced_v = layer_v_ref[:, :kv_len, :]
        scale = 1.0 / math.sqrt(self.head_dim)
        if kv_len >= 1024:
            page_size = attention_plan.page_size
            block_table = jnp.arange(kv_len // page_size, dtype=jnp.int32)
            length = positions[:1] + 1
            attn_out = pallas_paged_decode_attention(
                q,
                sliced_k.reshape(self.num_kv_heads, kv_len // page_size, page_size, self.head_dim),
                sliced_v.reshape(self.num_kv_heads, kv_len // page_size, page_size, self.head_dim),
                block_table,
                length,
                scale=scale,
                q_heads_per_kv_head=self.num_kv_groups,
                block_h=self.num_kv_groups,
                k_splits=attention_plan.k_splits,
                pages_per_compute_block=attention_plan.pages_per_compute_block,
            )
        else:
            mask = jnp.arange(kv_len, dtype=jnp.int32)[None, None, None, :] <= positions[0]
            attn_out = jax.nn.dot_product_attention(
                q,
                jnp.swapaxes(sliced_k, 0, 1),
                jnp.swapaxes(sliced_v, 0, 1),
                mask=mask,
                is_causal=False,
                scale=scale,
            )

        return linear_transposed(attn_out.reshape(attn_out.shape[0], -1), self._linear_param(f"{prefix}.o_proj.weight"))

    def _attention_prefill_ref(
        self,
        layer_idx: int,
        hidden_states: jax.Array,
        positions: jax.Array,
        layer_k_ref: jax.Ref,
        layer_v_ref: jax.Ref,
        *,
        cos: jax.Array,
        sin: jax.Array,
    ) -> jax.Array:
        prefix = f"model.layers.{layer_idx}.self_attn"
        qkv = linear_transposed(
            hidden_states,
            self._linear_param(f"{prefix}.qkv_proj.weight"),
            self.params.get(f"{prefix}.qkv_proj.bias"),
        )
        q, k, v = jnp.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v = v.reshape(-1, self.num_kv_heads, self.head_dim)

        if not bool(getattr(self.config, "attention_bias", True)):
            q = self._rms(f"{prefix}.q_norm.weight", q)[0]
            k = self._rms(f"{prefix}.k_norm.weight", k)[0]

        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        layer_k_ref[:, positions, :] = jnp.swapaxes(k, 0, 1)
        layer_v_ref[:, positions, :] = jnp.swapaxes(v, 0, 1)
        attn_out = jax.nn.dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
            implementation="cudnn",
        )
        return linear_transposed(attn_out.reshape(attn_out.shape[0], -1), self._linear_param(f"{prefix}.o_proj.weight"))

    def _mlp(self, layer_idx: int, hidden_states: jax.Array) -> jax.Array:
        prefix = f"model.layers.{layer_idx}.mlp"
        gate_up = linear_transposed(hidden_states, self._linear_param(f"{prefix}.gate_up_proj.weight"))
        gate, up = jnp.split(gate_up, 2, axis=-1)
        hidden_states = silu(gate) * up
        return linear_transposed(hidden_states, self._linear_param(f"{prefix}.down_proj.weight"))

    def __call__(
        self,
        input_ids: jax.Array,
        positions: jax.Array,
        kv_cache: KVCache,
        metadata: AttentionMetadata,
    ) -> tuple[jax.Array, KVCache]:
        hidden_states = self.embed(input_ids)
        residual = None
        cos_sin = self.rope_cache[positions]
        cos, sin = jnp.split(cos_sin, 2, axis=-1)
        for layer_idx in range(self.num_layers):
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.input_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states, kv_cache = self._attention(
                layer_idx,
                hidden_states,
                positions,
                kv_cache,
                metadata,
                cos,
                sin,
            )
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._mlp(layer_idx, hidden_states)
        hidden_states, _ = self._rms("model.norm.weight", hidden_states, residual)
        return hidden_states, kv_cache

    def compute_logits(self, hidden_states: jax.Array) -> jax.Array:
        if self.tie_word_embeddings:
            lm_head = self._linear_param("model.embed_tokens.weight")
            return linear_transposed(hidden_states, lm_head)
        else:
            lm_head = self._linear_param("lm_head.weight")
            return linear_transposed(hidden_states, lm_head)

    def compute_greedy_token(self, hidden_states: jax.Array) -> jax.Array:
        if self.tie_word_embeddings:
            lm_head = self._linear_param("model.embed_tokens.weight")
        else:
            lm_head = self._linear_param("lm_head.weight")
        return pallas_vocab_argmax(hidden_states, lm_head)

    def single_request_forward(
        self,
        input_ids: jax.Array,
        positions: jax.Array,
        k_cache: tuple[jax.Array, ...],
        v_cache: tuple[jax.Array, ...],
        *,
        is_prefill: bool,
        kv_len: int | None = None,
        attention_plan: AttentionPlan | None = None,
    ) -> tuple[jax.Array, tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        hidden_states = self.embed(input_ids)
        residual = None
        new_k_cache = []
        new_v_cache = []
        cos_sin = self.rope_cache[positions]
        cos, sin = jnp.split(cos_sin, 2, axis=-1)
        for layer_idx in range(self.num_layers):
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.input_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states, layer_k_cache, layer_v_cache = self._attention_contiguous(
                layer_idx,
                hidden_states,
                positions,
                k_cache[layer_idx],
                v_cache[layer_idx],
                is_prefill=is_prefill,
                kv_len=kv_len,
                attention_plan=attention_plan,
                cos=cos,
                sin=sin,
            )
            new_k_cache.append(layer_k_cache)
            new_v_cache.append(layer_v_cache)
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._mlp(layer_idx, hidden_states)
        hidden_states, _ = self._rms("model.norm.weight", hidden_states, residual)
        return hidden_states, tuple(new_k_cache), tuple(new_v_cache)

    def single_request_decode_ref(
        self,
        input_ids: jax.Array,
        positions: jax.Array,
        k_refs: tuple[jax.Ref, ...],
        v_refs: tuple[jax.Ref, ...],
        *,
        kv_len: int,
        attention_plan: AttentionPlan,
    ) -> jax.Array:
        hidden_states = self.embed(input_ids)
        residual = None
        cos_sin = self.rope_cache[positions]
        cos, sin = jnp.split(cos_sin, 2, axis=-1)
        for layer_idx in range(self.num_layers):
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.input_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._attention_contiguous_ref(
                layer_idx,
                hidden_states,
                positions,
                k_refs[layer_idx],
                v_refs[layer_idx],
                kv_len=kv_len,
                attention_plan=attention_plan,
                cos=cos,
                sin=sin,
            )
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._mlp(layer_idx, hidden_states)
        hidden_states, _ = self._rms("model.norm.weight", hidden_states, residual)
        return hidden_states

    def single_request_prefill_ref(
        self,
        input_ids: jax.Array,
        positions: jax.Array,
        k_refs: tuple[jax.Ref, ...],
        v_refs: tuple[jax.Ref, ...],
    ) -> jax.Array:
        hidden_states = self.embed(input_ids)
        residual = None
        cos_sin = self.rope_cache[positions]
        cos, sin = jnp.split(cos_sin, 2, axis=-1)
        for layer_idx in range(self.num_layers):
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.input_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._attention_prefill_ref(
                layer_idx,
                hidden_states,
                positions,
                k_refs[layer_idx],
                v_refs[layer_idx],
                cos=cos,
                sin=sin,
            )
            hidden_states, residual = self._rms(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight",
                hidden_states,
                residual,
            )
            hidden_states = self._mlp(layer_idx, hidden_states)
        hidden_states, _ = self._rms("model.norm.weight", hidden_states, residual)
        return hidden_states
