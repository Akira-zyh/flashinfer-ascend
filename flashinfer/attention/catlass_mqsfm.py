"""The CATLASS mixed-quantized sparse flash MLA entry.

The internal ``ascendc.mixed_quant_sparse_flash_mla`` op uses the
generic Torch tensor ABI. The reserved ``attention.*`` domain binds the separate
Attention POD ABI; this standalone eager package does not claim that framework
integration.
"""

from ..runtime import Backend


def mixed_quant_sparse_flash_mla(
    q,
    ori_kv,
    cmp_kv=None,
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
    cmp_topk_length=None,
    sinks=None,
    *,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    return_softmax_lse=False,
    backend="auto",
    kernel_id=None,
):
    """Run mixed-quantized sparse MLA on Ascend950 with CATLASS.

    Returns ``out`` (query-shaped, bf16/fp16) by default. When
    ``return_softmax_lse=True``, returns ``(out, lse)`` where ``lse`` is
    ``[s_q, h_q]`` fp32 (standard log-sum-exp including the sink term),
    matching the ``lse`` contract of FlashMLA ``decode``/``prefill``.
    Note the attention ``out`` here is bf16/fp16 (the FP8 cast lives in the
    downstream epilogue), unlike FlashMLA's fused FP8+scale output.

    Only SWA (sliding-window attention on the original KV) and CSA
    (compressed sparse attention) are exposed. Supported shapes always take a
    fused quantized-record path: SWA uses its own SWA kernel and CSA uses the
    CSA batched/generic kernels; no supported case falls back to dense KV
    materialization. Parameters that were previously
    accepted but are constant or internal-only are no longer part of this API:
    ``quant_mode`` (always 1), ``rope_head_dim`` (always 64),
    ``topk_value_mode`` (always 1), the original-KV sparse index/length pair
    (``ori_sparse_indices``/``ori_topk_length``, needed only by the OS/OCS
    routes which are not exposed), and ``metadata`` (the CANNBotDSL plan,
    never consumed by the CATLASS kernel). They are injected with their
    fixed values internally.

    ``q`` is a TND ``bfloat16``/``float16`` ``[T, N1, 512]`` tensor with ``N1``
    in 1..128 and an arbitrary token count. ``ori_kv`` holds paged 528-byte
    original KV records and ``cmp_kv`` holds paged 288-byte FP4 compressed
    records; both are ``uint8`` records addressed by token pages of any size
    (1..1024) and one KV head. ``cmp_sparse_indices`` selects the compressed
    top-k tokens per query row (``int32 [T, topk]``). The original branch is
    addressed by ``ori_block_table`` with an optional sliding window
    (``ori_mask_mode=4`` plus ``ori_win_left``/``ori_win_right``); noncausal
    (DSpark) draft blocks are expressed by the same window with
    ``ori_win_right > 0``. The compressed branch uses ``cmp_block_table``.
    ``sinks`` is FP32 per head. ``cmp_ratio`` is 1 or 2, and the SDPA scale
    defaults to ``512 ** -0.5``.

    The result is a query-shaped tensor taken from a per-shape round-robin pool
    of 4 buffers (graph-capture friendly): consecutive calls on the same shape
    rotate through the pool, so callers that must retain more than four results
    need to clone. Unsupported metadata fails at dispatch before allocation.
    The registered runner is ``CAPTURE_SAFE``:
    prepare it with fixed argument addresses via
    ``get_global_registry().get(kernel_id).runner.prepare(...)`` before a
    caller-owned ``torch.npu.graph`` capture, then invoke the same call inside
    capture. Replay reuses the prepared workspace and query-shaped output.
    """
    import torch

    from ..aclnn._ops import ensure_registered

    ensure_registered()
    options = dict(
        cmp_ratio=int(cmp_ratio),
        ori_mask_mode=int(ori_mask_mode),
        cmp_mask_mode=int(cmp_mask_mode),
        ori_win_left=int(ori_win_left),
        ori_win_right=int(ori_win_right),
        layout_q=str(layout_q),
        layout_kv=str(layout_kv),
        softmax_scale=None if softmax_scale is None else float(softmax_scale),
        return_softmax_lse=bool(return_softmax_lse),
        backend=backend.value if isinstance(backend, Backend) else backend,
        kernel_id=kernel_id,
    )
    out, lse = torch.ops.flashinfer.mixed_quant_sparse_flash_mla(
        q,
        ori_kv,
        cmp_kv,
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
        cmp_topk_length,
        sinks,
        **options,
    )
    if return_softmax_lse:
        return out, lse
    return out


# 兼容别名：对外算子名已去除 _catlass 后缀，保留旧名供既有调用方平滑迁移。
mixed_quant_sparse_flash_mla_catlass = mixed_quant_sparse_flash_mla

__all__ = ["mixed_quant_sparse_flash_mla", "mixed_quant_sparse_flash_mla_catlass"]
