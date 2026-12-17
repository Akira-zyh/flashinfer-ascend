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
        self._prepared = None
        self._signature = None

    @staticmethod
    def _inputs(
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
    ):
        return (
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
        )

    @staticmethod
    def _options(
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
        return_softmax_lse=False,
    ):
        return {
            "quant_mode": int(quant_mode),
            "cmp_ratio": int(cmp_ratio),
            "ori_mask_mode": int(ori_mask_mode),
            "cmp_mask_mode": int(cmp_mask_mode),
            "ori_win_left": int(ori_win_left),
            "ori_win_right": int(ori_win_right),
            "layout_q": str(layout_q),
            "layout_kv": str(layout_kv),
            "softmax_scale": None if softmax_scale is None else float(softmax_scale),
            "rope_head_dim": int(rope_head_dim),
            "topk_value_mode": int(topk_value_mode),
            "return_softmax_lse": bool(return_softmax_lse),
        }

    def _matching(self, inputs, options):
        return (
            self._signature is not None
            and self._prepared.on_current_stream()
            and all(
                left is right for left, right in zip(self._signature[0], inputs)
            )
            and self._signature[1] == options
        )

    def _prepare(self, inputs, options):
        q, *rest = inputs
        ori_kv = inputs[1]
        if ori_kv is None or int(ori_kv.shape[-1]) != 528:
            raise ValueError(
                "mixed_quant_sparse_flash_mla only supports 528-byte ori_kv records"
            )
        from .kernels import prepare_run_records
        run_options = dict(options)
        quant_mode = run_options.pop("quant_mode")
        # lse 开关由调用方经 options 传入（纳入 signature 以区分 plan 缓存）。
        want_lse = bool(run_options.pop("return_softmax_lse", False))
        self._prepared = prepare_run_records(q, quant_mode, **dict(zip(
            (
                "ori_kv",
                "cmp_kv",
                "ori_sparse_indices",
                "cmp_sparse_indices",
                "ori_block_table",
                "cmp_block_table",
                "cu_seqlens_q",
                "cu_seqlens_ori_kv",
                "cu_seqlens_cmp_kv",
                "seqused_q",
                "seqused_ori_kv",
                "seqused_cmp_kv",
                "cmp_residual_kv",
                "ori_topk_length",
                "cmp_topk_length",
                "sinks",
            ),
            rest,
        ), **run_options, return_softmax_lse=want_lse))
        self._signature = (inputs, options)
        return self._prepared

    def prepare(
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
        metadata=None,  # 兼容旧 18 参位置调用；忽略，不进 inputs/signature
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
        return_softmax_lse=False,
    ):
        """Compile and bind one fixed argument set outside graph capture."""
        import torch
        import torch_npu

        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("prepare mixed-quant sparse MLA outside graph capture")
        inputs = self._inputs(
            q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
            ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
            cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks,
        )
        options = self._options(
            quant_mode, cmp_ratio, ori_mask_mode, cmp_mask_mode,
            ori_win_left, ori_win_right, layout_q, layout_kv,
            softmax_scale, rope_head_dim, topk_value_mode,
            return_softmax_lse=return_softmax_lse,
        )
        with torch.npu.device(q.device), self._lock:
            return self._prepare(inputs, options)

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
        metadata=None,  # 兼容旧 18 参位置调用；忽略，不进 inputs/signature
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
        return_softmax_lse=False,
    ):
        import torch
        import torch_npu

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

        inputs = self._inputs(
            q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
            ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
            cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks,
        )
        options = self._options(
            quant_mode, cmp_ratio, ori_mask_mode, cmp_mask_mode,
            ori_win_left, ori_win_right, layout_q, layout_kv,
            softmax_scale, rope_head_dim, topk_value_mode,
            return_softmax_lse=return_softmax_lse,
        )

        def _result(prepared):
            # 默认保持旧的“仅返回 output”契约；显式 return_softmax_lse=True 时
            # 返回 (output, lse)，与 FlashMLA decode/prefill 的 lse 输出对齐。
            if return_softmax_lse:
                return prepared.output, prepared.lse
            return prepared.output

        with torch.npu.device(q.device):
            with self._lock:
                matching = self._matching(inputs, options)
                if torch_npu.npu.is_current_stream_capturing() and not matching:
                    raise RuntimeError(
                        "mixed-quant sparse MLA must be prepared with the captured "
                        "arguments before graph capture"
                    )
                if not matching:
                    prepared = self._prepare(inputs, dict(options))
                    return _result(prepared)
                self._prepared.run()
                return _result(self._prepared)
