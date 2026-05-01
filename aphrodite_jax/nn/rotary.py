from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np


def apply_rotary_emb(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return jnp.concatenate((y1, y2), axis=-1).astype(x.dtype)


@lru_cache(maxsize=8)
def build_rope_cache(
    head_size: int,
    max_position_embeddings: int,
    base: float,
    dtype: str,
) -> jax.Array:
    del dtype
    inv_freq = 1.0 / (base ** (np.arange(0, head_size, 2, dtype=np.float32) / head_size))
    t = np.arange(max_position_embeddings, dtype=np.float32)
    freqs = np.einsum("i,j->ij", t, inv_freq)
    return np.concatenate((np.cos(freqs), np.sin(freqs)), axis=-1)[:, None, :]


def apply_rope(
    positions: jax.Array,
    query: jax.Array,
    key: jax.Array,
    *,
    head_size: int,
    max_position_embeddings: int,
    base: float,
) -> tuple[jax.Array, jax.Array]:
    cache = build_rope_cache(head_size, max_position_embeddings, base, str(query.dtype))
    cos_sin = jnp.asarray(cache)[positions]
    cos, sin = jnp.split(cos_sin, 2, axis=-1)
    return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)
