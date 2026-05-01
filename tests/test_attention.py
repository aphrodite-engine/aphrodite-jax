import numpy as np

import jax.numpy as jnp

from aphrodite_jax.nn.attention import AttentionMetadata, PureJaxPagedAttention
from aphrodite_jax.nn.ops import softmax_attention


def test_pure_jax_paged_attention_matches_dense_prefill():
    backend = PureJaxPagedAttention(block_size=4)
    q = jnp.asarray(np.arange(24, dtype=np.float32).reshape(3, 2, 4) / 10.0)
    k = q + 0.25
    v = q - 0.5
    k_cache = jnp.zeros((8, 2, 4), dtype=jnp.float32)
    v_cache = jnp.zeros((8, 2, 4), dtype=jnp.float32)
    metadata = AttentionMetadata(
        is_prefill=True,
        slot_mapping=jnp.asarray([0, 1, 2], dtype=jnp.int32),
        block_tables=jnp.asarray([[0]], dtype=jnp.int32),
        cu_seqlens_q=jnp.asarray([0, 3], dtype=jnp.int32),
        cu_seqlens_k=jnp.asarray([0, 3], dtype=jnp.int32),
    )

    out, new_k, new_v = backend(q, k, v, k_cache, v_cache, metadata, scale=0.5, num_kv_groups=1)
    expected = softmax_attention(q, k, v, scale=0.5)

    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(new_k[:3]), np.asarray(k), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(new_v[:3]), np.asarray(v), rtol=1e-5, atol=1e-5)
