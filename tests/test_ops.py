import numpy as np

import jax
import jax.numpy as jnp

from aphrodite_jax.nn.ops import rms_norm, silu, softmax_attention, split_k_decode_attention
from aphrodite_jax.nn.pallas_attention import (
    pallas_gqa_looped_decode_attention,
    pallas_gqa_split_k_decode_attention,
    pallas_paged_decode_attention,
    pallas_split_k_decode_attention,
    pallas_vocab_argmax,
)
from aphrodite_jax.nn.rotary import apply_rotary_emb


def test_rms_norm_matches_numpy_reference():
    x = jnp.asarray([[1.0, 2.0, 3.0]], dtype=jnp.float32)
    weight = jnp.asarray([1.0, 0.5, 2.0], dtype=jnp.float32)
    out = rms_norm(x, weight, 1e-6)
    ref = np.asarray(x) / np.sqrt(np.mean(np.asarray(x) ** 2, axis=-1, keepdims=True) + 1e-6)
    ref = ref * np.asarray(weight)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-6)


def test_silu_and_rotary_shapes_and_values():
    x = jnp.asarray([-1.0, 0.0, 1.0], dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(silu(x)), np.asarray(x / (1.0 + jnp.exp(-x))), rtol=1e-6)

    q = jnp.asarray([[[1.0, 2.0, 3.0, 4.0]]], dtype=jnp.float32)
    cos = jnp.ones((1, 1, 2), dtype=jnp.float32)
    sin = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(apply_rotary_emb(q, cos, sin)), np.asarray(q), rtol=1e-6)


def test_split_k_decode_attention_matches_dense_attention():
    q = jnp.asarray(np.arange(8, dtype=np.float32).reshape(1, 2, 4) / 10.0)
    k = jnp.asarray(np.arange(40, dtype=np.float32).reshape(5, 2, 4) / 20.0)
    v = k - 0.25

    out = split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(4, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=1,
        num_splits=3,
    )
    expected = softmax_attention(
        q,
        k,
        v,
        scale=0.5,
        causal=True,
        query_positions=jnp.asarray([4], dtype=jnp.int32),
        key_positions=jnp.arange(5, dtype=jnp.int32),
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-5, atol=1e-5)


def test_pallas_split_k_decode_attention_matches_reference_on_gpu():
    if jax.default_backend() != "gpu":
        return
    q = jnp.asarray(np.arange(32, dtype=np.float32).reshape(1, 4, 8) / 10.0)
    k = jnp.asarray(np.arange(528, dtype=np.float32).reshape(33, 2, 8) / 50.0)
    v = k - 0.5
    out = pallas_split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(32, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=2,
        num_splits=4,
    )
    expected = split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(32, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=2,
        num_splits=4,
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-3, atol=5e-3)


def test_pallas_gqa_split_k_decode_attention_matches_reference_on_gpu():
    if jax.default_backend() != "gpu":
        return
    q = jnp.asarray(np.arange(64, dtype=np.float32).reshape(1, 8, 8) / 10.0)
    k = jnp.asarray(np.arange(528, dtype=np.float32).reshape(33, 2, 8) / 50.0)
    v = k - 0.5
    out = pallas_gqa_split_k_decode_attention(
        q,
        jnp.swapaxes(k, 0, 1),
        jnp.swapaxes(v, 0, 1),
        position=jnp.asarray(32, dtype=jnp.int32),
        scale=0.5,
        q_heads_per_kv_head=4,
        num_splits=4,
    )
    expected = split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(32, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=4,
        num_splits=4,
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-3, atol=5e-3)


def test_pallas_gqa_looped_decode_attention_matches_reference_on_gpu():
    if jax.default_backend() != "gpu":
        return
    q = jnp.asarray(np.arange(64, dtype=np.float32).reshape(1, 8, 8) / 10.0)
    k = jnp.asarray(np.arange(2112, dtype=np.float32).reshape(132, 2, 8) / 50.0)
    v = k - 0.5
    out = pallas_gqa_looped_decode_attention(
        q,
        jnp.swapaxes(k, 0, 1),
        jnp.swapaxes(v, 0, 1),
        position=jnp.asarray(131, dtype=jnp.int32),
        scale=0.5,
        q_heads_per_kv_head=4,
        k_splits=4,
        block_size=32,
    )
    expected = split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(131, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=4,
        num_splits=4,
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-3, atol=5e-3)


def test_pallas_paged_decode_attention_matches_reference_on_gpu():
    if jax.default_backend() != "gpu":
        return
    q = jnp.asarray(np.arange(64, dtype=np.float32).reshape(1, 8, 8) / 10.0)
    k = jnp.asarray(np.arange(2048, dtype=np.float32).reshape(128, 2, 8) / 50.0)
    v = k - 0.5
    k_pages = jnp.swapaxes(k, 0, 1).reshape(2, 16, 8, 8)
    v_pages = jnp.swapaxes(v, 0, 1).reshape(2, 16, 8, 8)
    out = pallas_paged_decode_attention(
        q,
        k_pages,
        v_pages,
        jnp.arange(16, dtype=jnp.int32),
        jnp.asarray([128], dtype=jnp.int32),
        scale=0.5,
        q_heads_per_kv_head=4,
        block_h=16,
        pages_per_compute_block=2,
        k_splits=4,
    )
    expected = split_k_decode_attention(
        q,
        k,
        v,
        position=jnp.asarray(127, dtype=jnp.int32),
        scale=0.5,
        num_kv_groups=4,
        num_splits=4,
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-3, atol=5e-3)


def test_pallas_vocab_argmax_matches_reference_on_gpu():
    if jax.default_backend() != "gpu":
        return
    rng = np.random.default_rng(0)
    hidden = jnp.asarray(rng.normal(size=(32,)).astype(np.float32))
    weight_t = jnp.asarray(rng.normal(size=(32, 133)).astype(np.float32))
    out = pallas_vocab_argmax(hidden, weight_t, block_vocab=32)
    expected = jnp.argmax(hidden.astype(jnp.float32) @ weight_t.astype(jnp.float32), axis=0).astype(jnp.int32)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))
