"""Backend-independent declaration for ascendc.mixed_quant_sparse_flash_mla.

The operator consumes paged quantized KV records. The original (windowed) branch
accepts the 528-byte FP8 group32 records of the deployed models; the compressed
branch accepts 288-byte FP4 group16 records and may be omitted, which selects
SWA. With compressed KV, ``cmp_sparse_indices`` is required and selects CSA.
Both block tables address token pages of any size. Sinks are
optional FP32 per head. Queries are TND or BSND with 1..128 heads and an
arbitrary token count, which covers Prefill, Decode and Draft.
"""

from flashinfer.operators.definition import OperatorDefinition

OP = "ascendc.mixed_quant_sparse_flash_mla"

TENSOR_SHAPES = (
    ("Tokens", "Heads", "D"),
    ("OriPages", "Page", "KvHeads", "OriRecordBytes"),
    ("CmpPages", "Page", "KvHeads", "CmpRecordBytes"),
)

MASK_MODES = (0, 3, 4)
QUANT_MODES = (1,)
ORI_RECORD_BYTES = (528,)
CMP_RECORD_BYTES = (288,)
MAX_HEADS = 128

OPERATOR = OperatorDefinition(
    name="mixed_quant_sparse_flash_mla",
    domain="attention",
    op=OP,
    public_entry=(
        "flashinfer.attention.catlass_mqsfm:mixed_quant_sparse_flash_mla"
    ),
    tensor_shapes=TENSOR_SHAPES,
    torch_declarations=lambda: torch_declarations(),
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _contract(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
              ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
              cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
              cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks,
              quantization, attributes):
    """Validate the public contract before any output allocation."""
    if len(q.shape) not in (3, 4) or int(q.shape[-1]) != 512:
        return "mixed-quant sparse MLA requires q [T, N1, 512] or [B, S1, N1, 512]"
    heads = int(q.shape[1] if len(q.shape) == 3 else q.shape[2])
    if not 1 <= heads <= MAX_HEADS:
        return "mixed-quant sparse MLA requires 1..%d query heads" % MAX_HEADS
    if _dtype(q) not in ("bfloat16", "float16"):
        return "mixed-quant sparse MLA requires bfloat16 or float16 queries"
    if ori_sparse_indices is not None:
        return "ori_sparse_indices is not supported (only SWA and CSA are exposed)"
    if ori_topk_length is not None:
        return "ori_topk_length is not supported (only SWA and CSA are exposed)"
    if cmp_kv is not None and cmp_sparse_indices is None:
        return "cmp_kv requires cmp_sparse_indices (HCA route is not supported)"
    if attributes["layout_q"] not in ("TND", "BSND"):
        return "mixed-quant sparse MLA requires TND or BSND queries"
    if attributes["layout_kv"] not in ("TND", "BSND", "PA_BBND"):
        return "mixed-quant sparse MLA requires TND, BSND or PA_BBND KV"
    if attributes["layout_kv"] != "PA_BBND" and attributes["layout_q"] != attributes["layout_kv"]:
        return "non-paged query and KV layouts must match"
    kv_ndim = 3 if attributes["layout_kv"] == "TND" else 4
    if ori_kv is None:
        return "mixed-quant sparse MLA requires original KV records"
    if (
        len(ori_kv.shape) != kv_ndim
        or int(ori_kv.shape[-2]) != 1
        or int(ori_kv.shape[-1]) not in ORI_RECORD_BYTES
    ):
        if kv_ndim == 3:
            return "TND original KV requires 528-byte records [rows, 1, 528]"
        return "original KV requires paged 528-byte records [pages, page, 1, 528]"
    if _dtype(ori_kv) != "uint8" or int(ori_kv.shape[1]) < 1:
        return "original KV requires uint8 records on token pages"
    if cmp_kv is not None:
        if (
            len(cmp_kv.shape) != kv_ndim
            or int(cmp_kv.shape[-2]) != 1
            or int(cmp_kv.shape[-1]) not in CMP_RECORD_BYTES
        ):
            if kv_ndim == 3:
                return "TND compressed KV requires 288-byte records [rows, 1, 288]"
            return "compressed KV requires paged 288-byte records [pages, page, 1, 288]"
        if _dtype(cmp_kv) != "uint8" or int(cmp_kv.shape[1]) < 1:
            return "compressed KV requires uint8 records on token pages"
    else:
        if cmp_sparse_indices is not None:
            return "compressed sparse indices require compressed KV"
        if attributes["cmp_mask_mode"] != 0:
            return "cmp_mask_mode must be 0 without compressed KV"
    if attributes["layout_q"] == "TND":
        if len(q.shape) != 3:
            return "TND query layout requires q [T1, N1, 512]"
        if cu_seqlens_q is None and seqused_q is None:
            return "TND queries require cu_seqlens_q or seqused_q"
        batch = (
            int(cu_seqlens_q.numel()) - 1
            if cu_seqlens_q is not None
            else int(seqused_q.numel())
        )
        total_rows = int(q.shape[0])
    else:
        if len(q.shape) != 4:
            return "BSND query layout requires q [B, S1, N1, 512]"
        batch = int(q.shape[0])
        total_rows = batch * int(q.shape[1])
    if ori_sparse_indices is not None and cmp_kv is not None and cmp_sparse_indices is None:
        return "original sparse indices with compressed KV require compressed sparse indices"
    for name, tensor in (
        ("original sparse indices", ori_sparse_indices),
        ("compressed sparse indices", cmp_sparse_indices),
    ):
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or len(tensor.shape) != 2:
            return name + " require int32 [T, topk]"
        if int(tensor.shape[0]) != total_rows:
            return name + " require one row per query token"
        if int(tensor.shape[1]) < 1:
            return name + " require topk >= 1"
    for name, tensor in (
        ("ori_topk_length", ori_topk_length),
        ("cmp_topk_length", cmp_topk_length),
    ):
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or int(tensor.numel()) != total_rows:
            return name + " requires int32 with one length per query token"
    if sinks is not None:
        if _dtype(sinks) != "float32" or tuple(sinks.shape) != (heads,):
            return "sinks require float32 [%d]" % heads
    if attributes["layout_kv"] == "PA_BBND":
        if ori_block_table is None:
            return "paged KV requires an original block table"
        if _dtype(ori_block_table) != "int32" or len(ori_block_table.shape) != 2:
            return "block tables require int32 [batch, pages]"
        if int(ori_block_table.shape[0]) != batch:
            return "original block table batch mismatch"
        if cmp_kv is not None:
            if cmp_block_table is None:
                return "paged KV requires a compressed block table"
            if _dtype(cmp_block_table) != "int32" or len(cmp_block_table.shape) != 2:
                return "block tables require int32 [batch, pages]"
            if int(cmp_block_table.shape[0]) != batch:
                return "compressed block table batch mismatch"
        if seqused_ori_kv is None:
            return "paged KV requires seqused_ori_kv"
        if cmp_kv is not None and seqused_cmp_kv is None:
            return "paged KV requires seqused_cmp_kv"
    elif attributes["layout_kv"] == "BSND":
        if int(ori_kv.shape[0]) != batch:
            return "original KV batch mismatch"
        if cmp_kv is not None and int(cmp_kv.shape[0]) != batch:
            return "compressed KV batch mismatch"
    else:
        if cu_seqlens_ori_kv is None and seqused_ori_kv is None:
            return "TND original KV requires cu_seqlens_ori_kv or seqused_ori_kv"
        if cmp_kv is not None and cu_seqlens_cmp_kv is None and seqused_cmp_kv is None:
            return "TND compressed KV requires cu_seqlens_cmp_kv or seqused_cmp_kv"
    for name, tensor, length in (
        ("cu_seqlens_q", cu_seqlens_q, batch + 1),
        ("cu_seqlens_ori_kv", cu_seqlens_ori_kv, batch + 1),
        ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv, batch + 1),
        ("seqused_q", seqused_q, batch),
        ("seqused_ori_kv", seqused_ori_kv, batch),
        ("seqused_cmp_kv", seqused_cmp_kv, batch),
        ("cmp_residual_kv", cmp_residual_kv, batch),
    ):
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or tuple(tensor.shape) != (length,):
            return name + " requires int32 [%d] metadata" % length
    if quantization["quant_mode"] not in QUANT_MODES:
        return "mixed-quant sparse MLA implements quant_mode=1"
    if int(quantization["cmp_ratio"]) not in (1, 2):
        return "cmp_ratio must be 1 or 2"
    if (
        attributes["ori_mask_mode"] not in MASK_MODES
        or attributes["cmp_mask_mode"] not in (0, 3)
    ):
        return "unsupported original/compressed mask mode"
    # 压缩侧 causal(3) 同时适用于全量/causal 原始侧(3)与滑窗原始侧(4)：稀疏 topk
    # 已决定参与列，kernel 的批量记录路径对两者等价。
    if attributes["cmp_mask_mode"] == 3 and attributes["ori_mask_mode"] not in (3, 4):
        return "cmp_mask_mode=3 requires ori_mask_mode=3 or 4"
    if attributes["ori_mask_mode"] == 4 and (
        attributes["ori_win_left"] < 0 or attributes["ori_win_right"] < 0
    ):
        return "ori_mask_mode=4 requires non-negative window bounds"
    if attributes["topk_value_mode"] not in (1, 2):
        return "mixed-quant sparse MLA implements topk_value_mode=1/2"
    if attributes["topk_value_mode"] == 2:
        if attributes["layout_q"] != "TND" or attributes["layout_kv"] != "PA_BBND":
            return "topk_value_mode=2 requires TND queries and PA_BBND KV"
        if ori_sparse_indices is None and cmp_sparse_indices is None:
            return "topk_value_mode=2 requires sparse indices"
    if attributes["rope_head_dim"] != 64:
        return "mixed-quant sparse MLA implements rope_head_dim=64"
    scale = attributes["softmax_scale"]
    if scale is not None and not scale > 0:
        return "softmax_scale must be positive"
    return "supported"


def _query_rows(q, layout_q):
    """有效 query 行数：TND 为 T，BSND 为 B*S1。"""
    if str(layout_q) == "TND":
        return int(q.shape[0])
    return int(q.shape[0]) * int(q.shape[1])


def _flatten_query_indices(indices, total_rows):
    """BSND 的稀疏索引常按 [B,S1,1,topk] 给出；统一压成 [B*S1, topk]。"""
    if indices is None or indices.dim() <= 2:
        return indices
    return indices.reshape(total_rows, int(indices.shape[-1]))


def _arguments(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
               ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
               cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
               cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks):
    return (
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks,
    )


def metadata_reason(q, ori_kv, cmp_kv, cmp_sparse_indices,
                    ori_block_table, cmp_block_table, cu_seqlens_q,
                    cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q,
                    seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
                    cmp_topk_length, sinks,
                    *, cmp_ratio=1, ori_mask_mode=0,
                    cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
                    layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
                    backend="auto", kernel_id=None):
    """Public metadata-only contract used by the facade and the fake kernel."""
    return _contract(
        q, ori_kv, cmp_kv, _FIXED_ORI_SPARSE_INDICES, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, _FIXED_ORI_TOPK_LENGTH, cmp_topk_length, sinks,
        dict(quant_mode=_FIXED_QUANT_MODE, cmp_ratio=int(cmp_ratio)),
        dict(ori_mask_mode=int(ori_mask_mode), cmp_mask_mode=int(cmp_mask_mode),
             ori_win_left=int(ori_win_left), ori_win_right=int(ori_win_right),
             layout_q=str(layout_q), layout_kv=str(layout_kv),
             softmax_scale=None if softmax_scale is None else float(softmax_scale),
             rope_head_dim=_FIXED_ROPE_HEAD_DIM,
             topk_value_mode=_FIXED_TOPK_VALUE_MODE),
    )


def _mqsfm(q, ori_kv, cmp_kv=None, cmp_sparse_indices=None,
           ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None,
           cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None,
           seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None,
           cmp_topk_length=None, sinks=None,
           *, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
           ori_win_left=-1, ori_win_right=-1, layout_q="TND",
           layout_kv="PA_BBND", softmax_scale=None,
           return_softmax_lse=False, backend="auto", kernel_id=None):
    """PrivateUse1 implementation; the public call enters through Torch schemas.

    Only SWA + CSA are exposed. Constant / internal-only inputs (quant_mode,
    rope_head_dim, topk_value_mode, original-KV sparse index/length, metadata)
    are injected with fixed values when calling the runner.
    """
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import resolve_operator_runner, run_selected

    attributes = dict(
        quant_mode=_FIXED_QUANT_MODE, cmp_ratio=int(cmp_ratio),
        ori_mask_mode=int(ori_mask_mode), cmp_mask_mode=int(cmp_mask_mode),
        ori_win_left=int(ori_win_left), ori_win_right=int(ori_win_right),
        layout_q=str(layout_q), layout_kv=str(layout_kv),
        softmax_scale=None if softmax_scale is None else float(softmax_scale),
        rope_head_dim=_FIXED_ROPE_HEAD_DIM,
        topk_value_mode=_FIXED_TOPK_VALUE_MODE,
    )
    total_rows = _query_rows(q, attributes["layout_q"])
    ori_sparse_indices = _flatten_query_indices(_FIXED_ORI_SPARSE_INDICES, total_rows)
    cmp_sparse_indices = _flatten_query_indices(cmp_sparse_indices, total_rows)
    tensors = _arguments(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, _FIXED_ORI_TOPK_LENGTH, cmp_topk_length, sinks,
    )
    contract = _contract(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, _FIXED_ORI_TOPK_LENGTH, cmp_topk_length, sinks,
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
    result = runner(
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, _FIXED_ORI_TOPK_LENGTH, cmp_topk_length, sinks,
        **attributes,
        return_softmax_lse=return_softmax_lse,
    )
    # torch schema 静态返回 (Tensor, Tensor?)：lse 仅在请求时有效。
    if return_softmax_lse:
        return result[0], result[1]
    return result, None


def _mqsfm_meta(q, ori_kv, cmp_kv=None,
                cmp_sparse_indices=None, ori_block_table=None,
                cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None,
                seqused_cmp_kv=None, cmp_residual_kv=None,
                cmp_topk_length=None, sinks=None, *,
                cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1,
                ori_win_right=-1, layout_q="TND", layout_kv="PA_BBND",
                softmax_scale=None,
                return_softmax_lse=False, backend="auto", kernel_id=None):
    """Allocate the query-shaped output from metadata only."""
    import torch

    total_rows = _query_rows(q, layout_q)
    cmp_sparse_indices = _flatten_query_indices(cmp_sparse_indices, total_rows)
    reason = metadata_reason(
        q, ori_kv, cmp_kv, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, cmp_topk_length, sinks,
        cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left,
        ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv,
        softmax_scale=softmax_scale, backend=backend, kernel_id=kernel_id,
    )
    if reason != "supported":
        raise ValueError(reason)
    # torch schema 返回 (Tensor, Tensor?)：lse 仅在 return_softmax_lse 时分配。
    # TND q=[T,N1,512] -> (T,N1)；BSND q=[B,S1,N1,512] -> (B*S1,N1)。
    heads = int(q.shape[1] if len(q.shape) == 3 else q.shape[2])
    lse = None
    if return_softmax_lse:
        lse = torch.empty((total_rows, heads), dtype=torch.float32, device=q.device)
    return torch.empty_like(q), lse


_SCHEMA = (
    "(Tensor q, Tensor ori_kv, Tensor? cmp_kv=None, "
    "Tensor? cmp_sparse_indices=None, "
    "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
    "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, "
    "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
    "Tensor? cmp_residual_kv=None, "
    "Tensor? cmp_topk_length=None, Tensor? sinks=None, "
    "*, int cmp_ratio=1, int ori_mask_mode=0, "
    "int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
    'str layout_q="TND", str layout_kv="PA_BBND", float? softmax_scale=None, '
    "bool return_softmax_lse=False, "
    'str? backend="auto", str? kernel_id=None) -> (Tensor, Tensor?)'
)

# Constant inputs that used to be part of the public schema but are now
# injected internally. Only SWA + CSA are exposed; OS/OCS routes (which need
# the original-KV sparse index/length pair) are not reachable from this API.
_FIXED_QUANT_MODE = 1
_FIXED_ROPE_HEAD_DIM = 64
_FIXED_TOPK_VALUE_MODE = 1
_FIXED_ORI_SPARSE_INDICES = None
_FIXED_ORI_TOPK_LENGTH = None
_FIXED_METADATA = None


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::mixed_quant_sparse_flash_mla",
            _SCHEMA,
            _mqsfm,
            _mqsfm_meta,
        ),
    )
