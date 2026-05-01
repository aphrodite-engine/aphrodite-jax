from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton


def _vocab_argmax_kernel(hidden_ref, weight_t_ref, max_ref, idx_ref, *, vocab_size: int):
    block_id = pl.program_id(0)

    hidden_dim = hidden_ref.shape[0]
    block_vocab = weight_t_ref.shape[1]
    vocab_offsets = block_id * block_vocab + jnp.arange(block_vocab, dtype=jnp.int32)
    valid = vocab_offsets < vocab_size

    hidden = hidden_ref[:].astype(jnp.float32)
    weight = weight_t_ref[:, :].astype(jnp.float32)
    logits = pl.dot(hidden[None, :], weight)[0]
    logits = jnp.where(valid, logits, jnp.finfo(jnp.float32).min)

    max_val = jnp.max(logits, axis=0)
    # Avoid dynamic indexing inside Pallas GPU lowering. Match jnp.argmax's
    # first-index tie break within each block.
    idx = jnp.min(
        jnp.where(logits == max_val, vocab_offsets, jnp.asarray(vocab_size, dtype=jnp.int32)),
        axis=0,
    )
    max_ref[0] = max_val
    idx_ref[0] = idx


def pallas_vocab_argmax(hidden: jax.Array, weight_t: jax.Array, *, block_vocab: int = 32) -> jax.Array:
    """Greedy lm_head projection without materializing full-vocabulary logits.

    Args:
        hidden: [hidden_size].
        weight_t: [hidden_size, vocab_size].
    """
    hidden_size = hidden.shape[0]
    vocab_size = weight_t.shape[1]
    num_blocks = (vocab_size + block_vocab - 1) // block_vocab
    padded_vocab = num_blocks * block_vocab
    pad_vocab = padded_vocab - vocab_size
    if pad_vocab:
        weight_t = jnp.pad(weight_t, ((0, 0), (0, pad_vocab)))

    block_max, block_idx = pl.pallas_call(
        partial(_vocab_argmax_kernel, vocab_size=vocab_size),
        out_shape=(
            jax.ShapeDtypeStruct((num_blocks,), jnp.float32),
            jax.ShapeDtypeStruct((num_blocks,), jnp.int32),
        ),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((hidden_size,), lambda block_id: (0,)),
            pl.BlockSpec((hidden_size, block_vocab), lambda block_id: (0, block_id)),
        ],
        out_specs=(
            pl.BlockSpec((1,), lambda block_id: (block_id,)),
            pl.BlockSpec((1,), lambda block_id: (block_id,)),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
        name="vocab_argmax",
    )(hidden, weight_t)

    best_block = jnp.argmax(block_max, axis=0)
    return block_idx[best_block].astype(jnp.int32)


def _decode_split_kernel(q_ref, k_ref, v_ref, position_ref, max_ref, den_ref, out_ref, *, scale: float):
    head_id = pl.program_id(0)
    split_id = pl.program_id(1)

    q = q_ref[0, :].astype(jnp.float32)
    k = k_ref[:, 0, :].astype(jnp.float32)
    v = v_ref[:, 0, :]

    block_size = k_ref.shape[0]
    offsets = split_id * block_size + jnp.arange(block_size, dtype=jnp.int32)
    valid = offsets <= position_ref[()]

    scores = jnp.sum(q[None, :] * k, axis=-1) * scale
    scores = jnp.where(valid, scores, jnp.finfo(jnp.float32).min)
    m = jnp.max(scores, axis=0)
    p = jnp.exp(scores - m)
    p = jnp.where(valid, p, 0.0)
    den = jnp.sum(p, axis=0)
    out = jnp.sum(p[:, None].astype(v.dtype) * v, axis=0)

    max_ref[0, 0] = m
    den_ref[0, 0] = den
    out_ref[0, 0, :] = out


def pallas_split_k_decode_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    position: jax.Array,
    scale: float,
    num_kv_groups: int,
    num_splits: int,
) -> jax.Array:
    """Pallas split-K single-token decode attention.

    Produces per-split online-softmax summaries with a custom GPU kernel, then
    uses regular JAX for the tiny cross-split reduction.
    """
    num_heads = q.shape[1]
    head_dim = q.shape[2]
    kv_len = k.shape[0]
    block_size = 1 << ((kv_len + num_splits - 1) // num_splits - 1).bit_length()
    padded_len = block_size * num_splits
    pad_len = padded_len - kv_len
    if pad_len:
        k = jnp.pad(k, ((0, pad_len), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, pad_len), (0, 0), (0, 0)))

    q_2d = q[0]

    def q_index(head_id, split_id):
        del split_id
        return (head_id, 0)

    def kv_index(head_id, split_id):
        return (split_id, head_id // num_kv_groups, 0)

    def split_index(head_id, split_id):
        return (head_id, split_id, 0)

    max_summary, den_summary, out_summary = pl.pallas_call(
        partial(_decode_split_kernel, scale=scale),
        out_shape=(
            jax.ShapeDtypeStruct((num_heads, num_splits), jnp.float32),
            jax.ShapeDtypeStruct((num_heads, num_splits), jnp.float32),
            jax.ShapeDtypeStruct((num_heads, num_splits, head_dim), v.dtype),
        ),
        grid=(num_heads, num_splits),
        in_specs=[
            pl.BlockSpec((1, head_dim), q_index),
            pl.BlockSpec((block_size, 1, head_dim), kv_index),
            pl.BlockSpec((block_size, 1, head_dim), kv_index),
            pl.BlockSpec((), lambda *_: ()),
        ],
        out_specs=(
            pl.BlockSpec((1, 1), lambda head_id, split_id: (head_id, split_id)),
            pl.BlockSpec((1, 1), lambda head_id, split_id: (head_id, split_id)),
            pl.BlockSpec((1, 1, head_dim), split_index),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
        name="decode_split_k_attention",
    )(q_2d, k, v, position)

    global_max = jnp.max(max_summary, axis=1)
    summary_scale = jnp.exp(max_summary - global_max[:, None])
    denom = jnp.sum(den_summary * summary_scale, axis=1)
    out = jnp.sum(out_summary.astype(jnp.float32) * summary_scale[:, :, None], axis=1) / denom[:, None]
    return out[None, :, :].astype(v.dtype)


def _gqa_decode_split_kernel(
    q_ref,
    k_ref,
    v_ref,
    position_ref,
    max_ref,
    den_ref,
    out_ref,
    *,
    scale: float,
    q_heads_per_kv_head: int,
):
    kv_head_id = pl.program_id(0)
    q_head_block_id = pl.program_id(1)
    split_id = pl.program_id(2)

    del kv_head_id

    _, block_h, head_dim = q_ref.shape
    block_size = k_ref.shape[1]

    q = q_ref[0, :, :].astype(jnp.float32)
    k = k_ref[0, :, :].astype(jnp.float32)
    v = v_ref[0, :, :]

    q_head_offsets = q_head_block_id * block_h + jnp.arange(block_h, dtype=jnp.int32)
    valid_q_head = q_head_offsets < q_heads_per_kv_head
    kv_offsets = split_id * block_size + jnp.arange(block_size, dtype=jnp.int32)
    valid_kv = kv_offsets <= position_ref[()]

    scores = pl.dot(q, k.T) * scale
    valid = valid_q_head[:, None] & valid_kv[None, :]
    scores = jnp.where(valid, scores, jnp.finfo(jnp.float32).min)
    m = jnp.max(scores, axis=1)
    p = jnp.exp(scores - m[:, None])
    p = jnp.where(valid, p, 0.0)
    den = jnp.sum(p, axis=1)
    out = pl.dot(p.astype(v.dtype), v)

    max_ref[0, 0, 0, :] = m
    den_ref[0, 0, 0, :] = den
    out_ref[0, 0, 0, :, :] = out.astype(out_ref.dtype)


def _gqa_decode_partition_kernel(
    q_ref,
    k_ref,
    v_ref,
    position_ref,
    max_ref,
    den_ref,
    out_ref,
    *,
    scale: float,
    q_heads_per_kv_head: int,
    block_size: int,
):
    kv_head_id = pl.program_id(0)
    q_head_block_id = pl.program_id(1)
    partition_id = pl.program_id(2)

    del kv_head_id

    _, block_h, head_dim = q_ref.shape
    partition_len = k_ref.shape[1]
    num_blocks = partition_len // block_size

    q = q_ref[0, :, :].astype(jnp.float32)
    q_head_offsets = q_head_block_id * block_h + jnp.arange(block_h, dtype=jnp.int32)
    valid_q_head = q_head_offsets < q_heads_per_kv_head

    m_i = jnp.full((block_h,), jnp.finfo(jnp.float32).min, dtype=jnp.float32)
    l_i = jnp.zeros((block_h,), dtype=jnp.float32)
    o_i = jnp.zeros((block_h, head_dim), dtype=jnp.float32)
    block_offsets = jnp.arange(block_size, dtype=jnp.int32)

    def body(block_id, carry):
        o_prev, m_prev, l_prev = carry
        token_offsets = partition_id * partition_len + block_id * block_size + block_offsets
        valid_kv = token_offsets <= position_ref[()]

        block_slice = pl.ds(block_id * block_size, block_size)
        k = k_ref[0, block_slice, :].astype(jnp.float32)
        v = v_ref[0, block_slice, :]

        scores = pl.dot(q, k.T) * scale
        valid = valid_q_head[:, None] & valid_kv[None, :]
        scores = jnp.where(valid, scores, jnp.finfo(jnp.float32).min)

        m_curr = jnp.max(scores, axis=1)
        m_next = jnp.maximum(m_prev, m_curr)
        correction = jnp.exp(m_prev - m_next)
        p = jnp.exp(scores - m_next[:, None])
        p = jnp.where(valid, p, 0.0)
        l_curr = jnp.sum(p, axis=1)
        l_next = correction * l_prev + l_curr
        o_curr = pl.dot(p.astype(v.dtype), v).astype(jnp.float32)
        o_next = correction[:, None] * o_prev + o_curr
        return o_next, m_next, l_next

    o_i, m_i, l_i = jax.lax.fori_loop(0, num_blocks, body, (o_i, m_i, l_i))

    max_ref[0, 0, 0, :] = m_i
    den_ref[0, 0, 0, :] = l_i
    out_ref[0, 0, 0, :, :] = o_i.astype(out_ref.dtype)


def _paged_decode_kernel(
    q_ref,
    k_pages_ref,
    v_pages_ref,
    block_tables_ref,
    length_ref,
    out_ref,
    den_ref,
    max_ref,
    *,
    pages_per_compute_block: int,
    mask_value: float,
    scale: float,
):
    partition_id = pl.program_id(2)
    block_h, head_dim = q_ref.shape
    page_size = k_pages_ref.shape[-2]
    pages_per_partition = block_tables_ref.shape[0]
    block_k = pages_per_compute_block * page_size

    q = q_ref[:, :]
    o_i = jnp.zeros((block_h, head_dim), dtype=jnp.float32)
    m_i = jnp.full((block_h,), jnp.finfo(jnp.float32).min, dtype=jnp.float32)
    l_i = jnp.zeros((block_h,), dtype=jnp.float32)
    log2e = 1.4426950408889634

    def body(block_id, carry):
        o_prev, m_prev, l_prev = carry

        table_slice = pl.ds(block_id * pages_per_compute_block, pages_per_compute_block)
        page_ids = block_tables_ref[table_slice]
        k = k_pages_ref[page_ids].reshape(block_k, head_dim)
        v = v_pages_ref[page_ids].reshape(block_k, head_dim)

        logits = pl.dot(q, k.T) * scale
        start_token = (partition_id * pages_per_partition + block_id * pages_per_compute_block) * page_size
        valid = jnp.arange(block_k, dtype=jnp.int32) + start_token < length_ref[0]
        logits = jnp.where(valid[None, :], logits, mask_value)

        m_curr = jnp.max(logits, axis=-1)
        m_next = jnp.maximum(m_prev, m_curr)
        correction = jnp.exp2((m_prev - m_next) * log2e)
        p = jnp.exp2((logits - m_next[:, None]) * log2e)
        p = jnp.where(valid[None, :], p, 0.0)
        l_curr = jnp.sum(p, axis=-1)
        l_next = correction * l_prev + l_curr
        o_next = correction[:, None] * o_prev + pl.dot(p.astype(v.dtype), v).astype(jnp.float32)
        return o_next, m_next, l_next

    start_page = partition_id * pages_per_partition
    end_page = jnp.minimum(pl.cdiv(length_ref[0], page_size), start_page + pages_per_partition)
    num_blocks = pl.cdiv(end_page - start_page, pages_per_compute_block)
    o_i, m_i, l_i = jax.lax.cond(
        start_page >= end_page,
        lambda: (o_i, m_i, l_i),
        lambda: jax.lax.fori_loop(0, num_blocks, body, (o_i, m_i, l_i)),
    )
    out_ref[:, :] = o_i.astype(out_ref.dtype)
    den_ref[:] = l_i
    max_ref[:] = m_i


def pallas_paged_decode_attention(
    q: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    block_table: jax.Array,
    length: jax.Array,
    *,
    scale: float,
    q_heads_per_kv_head: int,
    block_h: int = 16,
    pages_per_compute_block: int = 8,
    k_splits: int = 16,
) -> jax.Array:
    """Single-request paged GQA decode attention.

    This is a small adaptation of SGLang-JAX's paged attention kernel for the
    prototype's single-request contiguous cache. The cache is reshaped into
    pages before entering this function.
    """
    del q_heads_per_kv_head

    num_heads = q.shape[1]
    num_kv_heads, total_pages, page_size, head_dim = k_pages.shape
    pages_per_sequence = block_table.shape[0]
    if pages_per_sequence % k_splits:
        raise ValueError("pages_per_sequence must be divisible by k_splits")

    pages_per_partition = pages_per_sequence // k_splits
    if pages_per_partition % pages_per_compute_block:
        raise ValueError("pages_per_partition must be divisible by pages_per_compute_block")

    q_heads_per_kv_head = num_heads // num_kv_heads
    q_grouped = q[0].reshape(num_kv_heads, q_heads_per_kv_head, head_dim)
    if q_heads_per_kv_head % block_h:
        q_grouped = jnp.pad(q_grouped, ((0, 0), (0, -q_heads_per_kv_head % block_h), (0, 0)))

    q_head_splits = (q_heads_per_kv_head + block_h - 1) // block_h
    block_tables = block_table.reshape(k_splits, pages_per_partition)

    padded_q_heads = q_head_splits * block_h
    partial_out, partial_den, partial_max = pl.pallas_call(
        partial(
            _paged_decode_kernel,
            pages_per_compute_block=pages_per_compute_block,
            mask_value=-0.7 * float(jnp.finfo(jnp.float32).max),
            scale=scale,
        ),
        grid=(num_kv_heads, q_head_splits, k_splits),
        in_specs=[
            pl.BlockSpec((None, block_h, head_dim), lambda h, i, k: (h, i, 0)),
            pl.BlockSpec((None, total_pages, page_size, head_dim), lambda h, i, k: (h, 0, 0, 0)),
            pl.BlockSpec((None, total_pages, page_size, head_dim), lambda h, i, k: (h, 0, 0, 0)),
            pl.BlockSpec((None, pages_per_partition), lambda h, i, k: (k, 0)),
            pl.BlockSpec((1,), lambda h, i, k: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((None, None, block_h, head_dim), lambda h, i, k: (k, h, i, 0)),
            pl.BlockSpec((None, None, block_h), lambda h, i, k: (k, h, i)),
            pl.BlockSpec((None, None, block_h), lambda h, i, k: (k, h, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((k_splits, num_kv_heads, padded_q_heads, head_dim), q.dtype),
            jax.ShapeDtypeStruct((k_splits, num_kv_heads, padded_q_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_splits, num_kv_heads, padded_q_heads), jnp.float32),
        ],
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
        name="paged_decode_attention",
    )(q_grouped, k_pages, v_pages, block_tables, length)

    partial_out = partial_out[:, :, :q_heads_per_kv_head, :]
    partial_den = partial_den[:, :, :q_heads_per_kv_head]
    partial_max = partial_max[:, :, :q_heads_per_kv_head]
    global_max = jnp.max(partial_max, axis=0)
    correction = jnp.exp(partial_max - global_max[None, ...])
    out = jnp.sum(partial_out.astype(jnp.float32) * correction[..., None], axis=0)
    den = jnp.sum(partial_den * correction, axis=0)
    out = out / den[..., None]
    return out.reshape(1, num_heads, head_dim).astype(q.dtype)



def pallas_gqa_looped_decode_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    position: jax.Array,
    scale: float,
    q_heads_per_kv_head: int,
    k_splits: int,
    block_size: int = 128,
    block_h: int | None = None,
) -> jax.Array:
    """GQA decode attention with an in-kernel loop over K/V chunks.

    This mirrors SGLang-JAX's paged attention strategy: keep the split count
    modest and do several fixed-size K/V chunks per Pallas program, reducing
    cross-split summary traffic at long context.
    """
    num_heads = q.shape[1]
    num_kv_heads = k.shape[0]
    head_dim = q.shape[2]
    kv_len = k.shape[1]
    if block_h is None:
        block_h = 1 << (q_heads_per_kv_head - 1).bit_length()
    q_head_splits = (q_heads_per_kv_head + block_h - 1) // block_h

    partition_len = 1 << ((kv_len + k_splits - 1) // k_splits - 1).bit_length()
    if partition_len < block_size:
        partition_len = block_size
    if partition_len % block_size:
        partition_len = ((partition_len + block_size - 1) // block_size) * block_size
    padded_len = partition_len * k_splits
    pad_len = padded_len - kv_len
    if pad_len:
        k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0)))

    q_grouped = q[0].reshape(num_kv_heads, q_heads_per_kv_head, head_dim)
    if q_heads_per_kv_head % block_h:
        q_grouped = jnp.pad(q_grouped, ((0, 0), (0, -q_heads_per_kv_head % block_h), (0, 0)))

    def q_index(kv_head_id, q_head_block_id, split_id):
        del split_id
        return (kv_head_id, q_head_block_id, 0)

    def kv_index(kv_head_id, q_head_block_id, split_id):
        del q_head_block_id
        return (kv_head_id, split_id, 0)

    def summary_index(kv_head_id, q_head_block_id, split_id):
        return (kv_head_id, split_id, q_head_block_id, 0)

    def output_index(kv_head_id, q_head_block_id, split_id):
        return (kv_head_id, split_id, q_head_block_id, 0, 0)

    max_summary, den_summary, out_summary = pl.pallas_call(
        partial(
            _gqa_decode_partition_kernel,
            scale=scale,
            q_heads_per_kv_head=q_heads_per_kv_head,
            block_size=block_size,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((num_kv_heads, k_splits, q_head_splits, block_h), jnp.float32),
            jax.ShapeDtypeStruct((num_kv_heads, k_splits, q_head_splits, block_h), jnp.float32),
            jax.ShapeDtypeStruct((num_kv_heads, k_splits, q_head_splits, block_h, head_dim), v.dtype),
        ),
        grid=(num_kv_heads, q_head_splits, k_splits),
        in_specs=[
            pl.BlockSpec((1, block_h, head_dim), q_index),
            pl.BlockSpec((1, partition_len, head_dim), kv_index),
            pl.BlockSpec((1, partition_len, head_dim), kv_index),
            pl.BlockSpec((), lambda *_: ()),
        ],
        out_specs=(
            pl.BlockSpec((1, 1, 1, block_h), summary_index),
            pl.BlockSpec((1, 1, 1, block_h), summary_index),
            pl.BlockSpec((1, 1, 1, block_h, head_dim), output_index),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
        name="gqa_looped_decode_attention",
    )(q_grouped, k, v, position)

    global_max = jnp.max(max_summary, axis=1)
    summary_scale = jnp.exp(max_summary - global_max[:, None, :, :])
    denom = jnp.sum(den_summary * summary_scale, axis=1)
    out = jnp.sum(out_summary.astype(jnp.float32) * summary_scale[:, :, :, :, None], axis=1)
    out = out / denom[..., None]
    out = out.reshape(num_kv_heads, q_head_splits * block_h, head_dim)
    out = out[:, :q_heads_per_kv_head, :].reshape(1, num_heads, head_dim)
    return out.astype(v.dtype)


def pallas_gqa_split_k_decode_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    position: jax.Array,
    scale: float,
    q_heads_per_kv_head: int,
    num_splits: int,
    block_h: int | None = None,
) -> jax.Array:
    """GQA-aware split-K decode attention over K-major contiguous cache.

    Args:
        q: [1, num_q_heads, head_dim].
        k/v: [num_kv_heads, kv_len, head_dim].

    The kernel groups all query heads that share a KV head, so GQA models do
    not reload the same K/V cache once per query head.
    """
    num_heads = q.shape[1]
    num_kv_heads = k.shape[0]
    head_dim = q.shape[2]
    kv_len = k.shape[1]
    if block_h is None:
        block_h = 1 << (q_heads_per_kv_head - 1).bit_length()
    q_head_splits = (q_heads_per_kv_head + block_h - 1) // block_h

    block_size = 1 << ((kv_len + num_splits - 1) // num_splits - 1).bit_length()
    padded_len = block_size * num_splits
    pad_len = padded_len - kv_len
    if pad_len:
        k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0)))

    q_grouped = q[0].reshape(num_kv_heads, q_heads_per_kv_head, head_dim)
    if q_heads_per_kv_head % block_h:
        q_grouped = jnp.pad(q_grouped, ((0, 0), (0, -q_heads_per_kv_head % block_h), (0, 0)))

    def q_index(kv_head_id, q_head_block_id, split_id):
        del split_id
        return (kv_head_id, q_head_block_id, 0)

    def kv_index(kv_head_id, q_head_block_id, split_id):
        del q_head_block_id
        return (kv_head_id, split_id, 0)

    def summary_index(kv_head_id, q_head_block_id, split_id):
        return (kv_head_id, split_id, q_head_block_id, 0)

    def output_index(kv_head_id, q_head_block_id, split_id):
        return (kv_head_id, split_id, q_head_block_id, 0, 0)

    max_summary, den_summary, out_summary = pl.pallas_call(
        partial(
            _gqa_decode_split_kernel,
            scale=scale,
            q_heads_per_kv_head=q_heads_per_kv_head,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((num_kv_heads, num_splits, q_head_splits, block_h), jnp.float32),
            jax.ShapeDtypeStruct((num_kv_heads, num_splits, q_head_splits, block_h), jnp.float32),
            jax.ShapeDtypeStruct((num_kv_heads, num_splits, q_head_splits, block_h, head_dim), v.dtype),
        ),
        grid=(num_kv_heads, q_head_splits, num_splits),
        in_specs=[
            pl.BlockSpec((1, block_h, head_dim), q_index),
            pl.BlockSpec((1, block_size, head_dim), kv_index),
            pl.BlockSpec((1, block_size, head_dim), kv_index),
            pl.BlockSpec((), lambda *_: ()),
        ],
        out_specs=(
            pl.BlockSpec((1, 1, 1, block_h), summary_index),
            pl.BlockSpec((1, 1, 1, block_h), summary_index),
            pl.BlockSpec((1, 1, 1, block_h, head_dim), output_index),
        ),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
        name="gqa_decode_split_k_attention",
    )(q_grouped, k, v, position)

    global_max = jnp.max(max_summary, axis=1)
    summary_scale = jnp.exp(max_summary - global_max[:, None, :, :])
    denom = jnp.sum(den_summary * summary_scale, axis=1)
    out = jnp.sum(out_summary.astype(jnp.float32) * summary_scale[:, :, :, :, None], axis=1)
    out = out / denom[..., None]
    out = out.reshape(num_kv_heads, q_head_splits * block_h, head_dim)
    out = out[:, :q_heads_per_kv_head, :].reshape(1, num_heads, head_dim)
    return out.astype(v.dtype)
