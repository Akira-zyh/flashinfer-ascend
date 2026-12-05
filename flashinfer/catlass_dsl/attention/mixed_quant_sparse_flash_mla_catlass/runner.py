"""Compile with CATLASS and launch on the calling TorchNPU stream."""

from threading import Lock


class CatlassMixedQuantSparseFlashMlaRunner:
    """Forward the public Tensor ABI to the CATLASS kernel.

    The kernel owns its JIT cache and submits every launch on the current
    TorchNPU stream, so the runner only enforces the shared JIT policy and
    rebuilds the keyword arguments from the declared public order.
    """

    def __init__(self, _descriptor):
        self._lock = Lock()

    def __call__(
        self,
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
        *,
        quant_mode,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
        softmax_scale,
        rope_head_dim,
        topk_value_mode,
    ):
        import torch

        from flashinfer import config

        if config.jit_disabled():
            raise RuntimeError("CATLASS requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from catlass import tla  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS requires ascend-catlass. Install the 'catlass' extra."
            ) from error

        from .kernels import run

        with torch.npu.device(q.device):
            with self._lock:
                output, _ = run(
                    q,
                    int(quant_mode),
                    ori_kv=ori_kv,
                    cmp_kv=cmp_kv,
                    ori_sparse_indices=ori_sparse_indices,
                    cmp_sparse_indices=cmp_sparse_indices,
                    ori_block_table=ori_block_table,
                    cmp_block_table=cmp_block_table,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_ori_kv=cu_seqlens_ori_kv,
                    cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
                    seqused_q=seqused_q,
                    seqused_ori_kv=seqused_ori_kv,
                    seqused_cmp_kv=seqused_cmp_kv,
                    cmp_residual_kv=cmp_residual_kv,
                    ori_topk_length=ori_topk_length,
                    cmp_topk_length=cmp_topk_length,
                    sinks=sinks,
                    metadata=metadata,
                    rope_head_dim=rope_head_dim,
                    softmax_scale=softmax_scale,
                    cmp_ratio=int(cmp_ratio),
                    ori_mask_mode=int(ori_mask_mode),
                    cmp_mask_mode=int(cmp_mask_mode),
                    ori_win_left=int(ori_win_left),
                    ori_win_right=int(ori_win_right),
                    layout_q=layout_q,
                    layout_kv=layout_kv,
                    topk_value_mode=int(topk_value_mode),
                    return_softmax_lse=False,
                )
        return output
