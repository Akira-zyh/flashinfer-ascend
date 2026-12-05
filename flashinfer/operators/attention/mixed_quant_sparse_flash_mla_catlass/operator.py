"""Backend-independent declaration for ascendc.mixed_quant_sparse_flash_mla_catlass.

The operator consumes paged quantized KV records: the original (windowed) branch
uses 608-byte FP8 records, the compressed branch uses 320-byte FP4 records. Both
block tables address 128-token pages, and the sparse indices select the top-k
compressed tokens per query row. Sinks are FP32 per head. The reviewed contract
covers a TND query of ``[T, 64, 512]`` with a compressed ratio of two.
"""

from flashinfer.operators.definition import OperatorDefinition

OP = "ascendc.mixed_quant_sparse_flash_mla_catlass"

TENSOR_SHAPES = (
    ("Tokens", "Heads", "D"),
    ("OriPages", "Page", "KvHeads", "OriRecordBytes"),
    ("CmpPages", "Page", "KvHeads", "CmpRecordBytes"),
)

MASK_MODES = (0, 4)
QUANT_MODES = (1,)
CMP_RATIOS = (1, 2)

OPERATOR = OperatorDefinition(
    name="mixed_quant_sparse_flash_mla_catlass",
    domain="attention",
    op=OP,
    public_entry=(
        "flashinfer.attention.catlass_mqsfm:mixed_quant_sparse_flash_mla_catlass"
    ),
    tensor_shapes=TENSOR_SHAPES,
    torch_declarations=lambda: torch_declarations(),
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _contract(q, ori_kv, cmp_kv, cmp_sparse_indices, ori_block_table,
              cmp_block_table, cu_seqlens_q, seqused_q, seqused_cmp_kv, sinks,
              quantization, attributes):
    """Validate the reviewed TND/paged contract before any output allocation."""
    if len(q.shape) != 3 or q.shape[-1] != 512 or q.shape[1] != 64:
        return "mixed-quant sparse MLA requires q [T, 64, 512]"
    if int(q.shape[0]) % 32:
        return "mixed-quant sparse MLA requires a query token count multiple of 32"
    if _dtype(q) != "bfloat16":
        return "mixed-quant sparse MLA requires bfloat16 queries"
    if ori_kv is None:
        return "mixed-quant sparse MLA requires original KV records"
    if len(ori_kv.shape) != 4 or ori_kv.shape[-2] != 1 or ori_kv.shape[-1] != 608:
        return "original KV requires paged 608-byte records [pages, 128, 1, 608]"
    if _dtype(ori_kv) != "uint8" or int(ori_kv.shape[1]) != 128:
        return "original KV requires uint8 records on 128-token pages"
    if cmp_kv is None:
        return "mixed-quant sparse MLA requires compressed KV records"
    if len(cmp_kv.shape) != 4 or cmp_kv.shape[-2] != 1 or cmp_kv.shape[-1] != 320:
        return "compressed KV requires paged 320-byte records [pages, 128, 1, 320]"
    if _dtype(cmp_kv) != "uint8" or int(cmp_kv.shape[1]) != 128:
        return "compressed KV requires uint8 records on 128-token pages"
    if cmp_sparse_indices is None:
        return "mixed-quant sparse MLA requires compressed sparse indices"
    if _dtype(cmp_sparse_indices) != "int32" or len(cmp_sparse_indices.shape) != 2:
        return "compressed sparse indices require int32 [T, topk]"
    if int(cmp_sparse_indices.shape[0]) != int(q.shape[0]):
        return "compressed sparse indices require one row per query token"
    if sinks is None or _dtype(sinks) != "float32" or tuple(sinks.shape) != (64,):
        return "sinks require float32 [64]"
    if ori_block_table is None or cmp_block_table is None:
        return "paged KV requires both original and compressed block tables"
    if _dtype(ori_block_table) != "int32" or len(ori_block_table.shape) != 2:
        return "block tables require int32 [batch, pages]"
    if _dtype(cmp_block_table) != "int32" or len(cmp_block_table.shape) != 2:
        return "block tables require int32 [batch, pages]"
    if cu_seqlens_q is None or seqused_q is None:
        return "TND queries require cu_seqlens_q and seqused_q"
    for name, tensor, length in (
        ("cu_seqlens_q", cu_seqlens_q, int(ori_block_table.shape[0]) + 1),
        ("seqused_q", seqused_q, int(ori_block_table.shape[0])),
        ("seqused_cmp_kv", seqused_cmp_kv, int(ori_block_table.shape[0])),
    ):
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or tuple(tensor.shape) != (length,):
            return name + " requires int32 [batch] metadata"
    if attributes["layout_q"] != "TND" or attributes["layout_kv"] != "PA_BBND":
        return "mixed-quant sparse MLA requires TND queries and PA_BBND KV"
    if quantization["quant_mode"] not in QUANT_MODES:
        return "mixed-quant sparse MLA implements quant_mode=1"
    if quantization["cmp_ratio"] not in CMP_RATIOS:
        return "cmp_ratio must be 1 or 2"
    if attributes["ori_mask_mode"] not in MASK_MODES or attributes["cmp_mask_mode"] != 0:
        return "unsupported original/compressed mask mode"
    if attributes["topk_value_mode"] != 1:
        return "mixed-quant sparse MLA implements topk_value_mode=1"
    if attributes["rope_head_dim"] != 64:
        return "mixed-quant sparse MLA implements rope_head_dim=64"
    scale = attributes["softmax_scale"]
    if scale is not None and not scale > 0:
        return "softmax_scale must be positive"
    return "supported"


def _arguments(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
               ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
               cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
               cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata):
    return (
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
    )


def metadata_reason(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
                    ori_block_table, cmp_block_table, cu_seqlens_q,
                    cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q,
                    seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
                    ori_topk_length, cmp_topk_length, sinks, metadata,
                    *, quant_mode=1, cmp_ratio=1, ori_mask_mode=0,
                    cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
                    layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
                    rope_head_dim=64, topk_value_mode=1, backend="auto",
                    kernel_id=None):
    """Public metadata-only contract used by the facade and the fake kernel."""
    return _contract(
        q, ori_kv, cmp_kv, cmp_sparse_indices, ori_block_table, cmp_block_table,
        cu_seqlens_q, seqused_q, seqused_cmp_kv, sinks,
        dict(quant_mode=int(quant_mode), cmp_ratio=int(cmp_ratio)),
        dict(ori_mask_mode=int(ori_mask_mode), cmp_mask_mode=int(cmp_mask_mode),
             layout_q=str(layout_q), layout_kv=str(layout_kv),
             softmax_scale=None if softmax_scale is None else float(softmax_scale),
             rope_head_dim=int(rope_head_dim),
             topk_value_mode=int(topk_value_mode)),
    )


def _mqsfm(q, ori_kv, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
           ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None,
           cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None,
           seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None,
           ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None,
           *, quant_mode=1, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
           ori_win_left=-1, ori_win_right=-1, layout_q="TND",
           layout_kv="PA_BBND", softmax_scale=None, rope_head_dim=64,
           topk_value_mode=1, backend="auto", kernel_id=None):
    """PrivateUse1 implementation; the public call enters through Torch schemas."""
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import resolve_operator_runner, run_selected

    attributes = dict(
        quant_mode=int(quant_mode), cmp_ratio=int(cmp_ratio),
        ori_mask_mode=int(ori_mask_mode), cmp_mask_mode=int(cmp_mask_mode),
        ori_win_left=int(ori_win_left), ori_win_right=int(ori_win_right),
        layout_q=str(layout_q), layout_kv=str(layout_kv),
        softmax_scale=None if softmax_scale is None else float(softmax_scale),
        rope_head_dim=int(rope_head_dim),
        topk_value_mode=int(topk_value_mode),
    )
    tensors = _arguments(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
    )
    contract = _contract(
        q, ori_kv, cmp_kv, cmp_sparse_indices, ori_block_table, cmp_block_table,
        cu_seqlens_q, seqused_q, seqused_cmp_kv, sinks,
        dict(quant_mode=attributes["quant_mode"],
             cmp_ratio=attributes["cmp_ratio"]),
        attributes,
    )
    signature = build_signature(
        OP,
        tuple(tensor for tensor in tensors if tensor is not None),
        specializations={"tensor_contract": contract},
    )
    _, runner = resolve_operator_runner(
        OP, tensors, None, signature, hardware=current_hardware(),
        backend=None if backend in (None, "auto") else backend,
        kernel_id=kernel_id, select=dispatch, fallback=run_selected,
    )
    return runner(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
        **attributes,
    )


def _mqsfm_meta(q, ori_kv, cmp_kv=None, ori_sparse_indices=None,
                cmp_sparse_indices=None, ori_block_table=None,
                cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None,
                seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None,
                cmp_topk_length=None, sinks=None, metadata=None, *, quant_mode=1,
                cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1,
                ori_win_right=-1, layout_q="TND", layout_kv="PA_BBND",
                softmax_scale=None, rope_head_dim=64, topk_value_mode=1,
                backend="auto", kernel_id=None):
    """Allocate the query-shaped output from metadata only."""
    import torch

    reason = metadata_reason(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata,
        quant_mode=quant_mode, cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left,
        ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv,
        softmax_scale=softmax_scale, rope_head_dim=rope_head_dim,
        topk_value_mode=topk_value_mode, backend=backend, kernel_id=kernel_id,
    )
    if reason != "supported":
        raise ValueError(reason)
    return torch.empty_like(q)


_SCHEMA = (
    "(Tensor q, Tensor ori_kv, Tensor? cmp_kv=None, "
    "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
    "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
    "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, "
    "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
    "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, "
    "Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? metadata=None, "
    "*, int quant_mode=1, int cmp_ratio=1, int ori_mask_mode=0, "
    "int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
    'str layout_q="TND", str layout_kv="PA_BBND", float? softmax_scale=None, '
    "int rope_head_dim=64, int topk_value_mode=1, "
    'str? backend="auto", str? kernel_id=None) -> Tensor'
)


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::mixed_quant_sparse_flash_mla_catlass",
            _SCHEMA,
            _mqsfm,
            _mqsfm_meta,
        ),
    )
