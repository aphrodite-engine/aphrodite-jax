import math

import jax
import jax.numpy as jnp


def silu(x: jax.Array) -> jax.Array:
    return x * jax.nn.sigmoid(x)


def rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    out = xf * jax.lax.rsqrt(var + eps)
    return (out.astype(orig_dtype) * weight).astype(orig_dtype)


def rms_norm_with_residual(
    x: jax.Array,
    residual: jax.Array | None,
    weight: jax.Array,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    if residual is None:
        return rms_norm(x, weight, eps), x
    orig_dtype = x.dtype
    combined_f = x.astype(jnp.float32) + residual.astype(jnp.float32)
    var = jnp.mean(jnp.square(combined_f), axis=-1, keepdims=True)
    out = combined_f * jax.lax.rsqrt(var + eps)
    combined = combined_f.astype(orig_dtype)
    return (out.astype(orig_dtype) * weight).astype(orig_dtype), combined


def linear(x: jax.Array, weight: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    out = jnp.matmul(x, weight.T)
    if bias is not None:
        out = out + bias
    return out


def linear_transposed(x: jax.Array, weight_t: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    out = jnp.matmul(x, weight_t)
    if bias is not None:
        out = out + bias
    return out


def softmax_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    scale: float | None = None,
    causal: bool = True,
    query_positions: jax.Array | None = None,
    key_positions: jax.Array | None = None,
) -> jax.Array:
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = jnp.einsum("qhd,khd->hqk", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    if causal:
        if query_positions is None:
            query_positions = jnp.arange(q.shape[0], dtype=jnp.int32)
        if key_positions is None:
            key_positions = jnp.arange(k.shape[0], dtype=jnp.int32)
        mask = query_positions[None, :, None] >= key_positions[None, None, :]
        scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    return jnp.einsum("hqk,khd->qhd", probs, v)


def split_k_decode_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    position: jax.Array,
    scale: float,
    num_kv_groups: int,
    num_splits: int,
) -> jax.Array:
    """Single-token split-K attention with a stable cross-split reduction.

    This is meant for long-context decode. It exposes parallel work across the
    sequence dimension to XLA without materializing a full attention matrix.
    """
    if num_kv_groups != 1:
        k = jnp.repeat(k, num_kv_groups, axis=1)
        v = jnp.repeat(v, num_kv_groups, axis=1)

    kv_len = k.shape[0]
    chunk_size = (kv_len + num_splits - 1) // num_splits
    padded_len = chunk_size * num_splits
    pad_len = padded_len - kv_len
    k = jnp.pad(k, ((0, pad_len), (0, 0), (0, 0)))
    v = jnp.pad(v, ((0, pad_len), (0, 0), (0, 0)))
    k = k.reshape(num_splits, chunk_size, k.shape[1], k.shape[2])
    v = v.reshape(num_splits, chunk_size, v.shape[1], v.shape[2])

    token_positions = jnp.arange(padded_len, dtype=jnp.int32).reshape(num_splits, chunk_size)
    valid = token_positions <= position

    q = q[0].astype(jnp.float32)
    scores = jnp.einsum("hd,skhd->shk", q, k.astype(jnp.float32)) * scale
    scores = jnp.where(valid[:, None, :], scores, jnp.finfo(jnp.float32).min)

    split_max = jnp.max(scores, axis=-1)
    exp_scores = jnp.exp(scores - split_max[:, :, None])
    split_den = jnp.sum(exp_scores, axis=-1)
    split_out = jnp.einsum("shk,skhd->shd", exp_scores.astype(v.dtype), v)

    global_max = jnp.max(split_max, axis=0)
    split_scale = jnp.exp(split_max - global_max[None, :])
    denom = jnp.sum(split_den * split_scale, axis=0)
    out = jnp.sum(split_out.astype(jnp.float32) * split_scale[:, :, None], axis=0) / denom[:, None]
    return out[None, :, :].astype(v.dtype)

