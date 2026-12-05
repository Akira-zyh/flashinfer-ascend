"""The CATLASS mixed-quantized sparse flash MLA entry.

The internal ``ascendc.mixed_quant_sparse_flash_mla_catlass`` op uses the
generic Torch tensor ABI. The reserved ``attention.*`` domain binds the separate
Attention POD ABI; this standalone eager package does not claim that framework
integration.
"""

from ..runtime import Backend


def mixed_quant_sparse_flash_mla_catlass(
    q,
    ori_kv,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    *,
    quant_mode=1,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    rope_head_dim=64,
    topk_value_mode=1,
    backend="auto",
    kernel_id=None,
):
    """Run mixed-quantized sparse MLA on Ascend950 with CATLASS.

    ``q`` is a TND bfloat16 ``[T, 64, 512]`` tensor with ``T`` a multiple of 32.
    ``ori_kv`` holds paged 608-byte original KV records and ``cmp_kv`` holds
    paged 320-byte FP4 compressed records; both use 128-token pages and one KV
    head. ``cmp_sparse_indices`` selects the compressed top-k tokens per query
    row. The original branch is addressed by ``ori_block_table`` with an optional
    sliding window (``ori_mask_mode=4`` plus ``ori_win_left``/``ori_win_right``);
    the compressed branch uses ``cmp_block_table``. ``sinks`` is FP32 per head.
    ``cmp_ratio`` is 1 or 2, ``quant_mode`` is 1, and the SDPA scale defaults to
    ``512 ** -0.5``.

    The result is a fresh query-shaped tensor and unsupported metadata fails at
    dispatch before allocation. The registered runner is ``CAPTURE_SAFE``:
    prepare it with fixed argument addresses via
    ``get_global_registry().get(kernel_id).runner.prepare(...)`` before a
    caller-owned ``torch.npu.graph`` capture, then invoke the same call inside
    capture. Replay reuses the prepared workspace and query-shaped output.
    """
    import torch

    from ..aclnn._ops import ensure_registered

    ensure_registered()
    options = dict(
        quant_mode=int(quant_mode),
        cmp_ratio=int(cmp_ratio),
        ori_mask_mode=int(ori_mask_mode),
        cmp_mask_mode=int(cmp_mask_mode),
        ori_win_left=int(ori_win_left),
        ori_win_right=int(ori_win_right),
        layout_q=str(layout_q),
        layout_kv=str(layout_kv),
        softmax_scale=None if softmax_scale is None else float(softmax_scale),
        rope_head_dim=int(rope_head_dim),
        topk_value_mode=int(topk_value_mode),
        backend=backend.value if isinstance(backend, Backend) else backend,
        kernel_id=kernel_id,
    )
    return torch.ops.flashinfer.mixed_quant_sparse_flash_mla_catlass(
        q,
        ori_kv,
        cmp_kv,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
        sinks,
        metadata,
        **options,
    )


__all__ = ["mixed_quant_sparse_flash_mla_catlass"]
