"""DS4.1 MLA prolog: fused projection, norm, quantization and RoPE.

The public contract is one BF16 token block ``x`` of shape ``[T, 5120]`` with
``T`` in ``[1, 65536]`` and a local Q head count ``q_head_num`` in ``[1, 64]``.
The KV row is always scattered into ``kv_cache`` in place: the kernel writes the
512 values of each token to the cache row addressed by ``cache_index[T, 2]``.
There is no fresh KV output and no diagnostic mode. Rows not addressed by
``cache_index`` are untouched sentinels.

The fused chain is:

1. ``x @ w_qa.T`` then RMSNorm with ``norm_weight_qa``; the same BF16
   normalized row is the required output ``qr[T, 1280] = q_norm(wq_a(x))``;
2. dynamic per-token INT8 quantization of the normalized Q-LoRA activation;
3. INT8 ``@ w_qb`` with per-token and per-output-channel dequantization;
4. partial RoPE on the last 64 of 512 head channels, producing
   ``q_output[T, q_head_num, 512]``;
5. ``x @ w_kv.T`` then RMSNorm with ``norm_weight_kv``, partial RoPE, and an
   in-place scatter of the 512 values into the ``kv_cache`` rows addressed by
   ``cache_index[T, 2]`` (``page`` then ``row``). ``kv_cache`` is
   ``[P, B, 1, 512]``: the caller chooses the page count P and the slots per
   page B, only the 512-value row width is fixed.

``rms_norm_eps`` is the FP32 epsilon added to both RMSNorm branches; the
default ``1e-6`` preserves the frozen contract and DS4.1 callers may pass
``1e-20``. It must be finite and strictly positive.

``q_head_num`` is the local Q head count in ``[1, 64]`` (default ``64``). TP
sharding is the caller's responsibility: one device processes only its local
heads and never communicates across cards. ``w_qa`` is BF16 ``[1280, 5120]``
and ``w_kv`` is BF16 ``[512, 5120]``; both are plain ND by default and may be
passed with FRACTAL_NZ storage (same logical shape) to use the pre-packed
fractal L1 copy. The two projection weights must share one layout. ``w_qb`` is
``[q_head_num*16, 80, 16, 32]`` INT8 FRACTAL_NZ, ``w_qb_dscale`` is
``[q_head_num*512]``, ``q_output`` is ``[T, q_head_num, 512]`` and ``qr`` stays
``[T, 1280]`` because Q-LoRA is not sharded. The default ``64`` keeps the
previous byte-exact device behavior.

``w_qb_dscale`` is required for the INT8 ``w_qb``: it is the per-output-channel
dequantization scale. The Python entry keeps an optional ``None`` default, but
``None`` is rejected at the Torch implementation boundary; there is no
identity-scale fallback.

The public Torch schemas declare the in-place update of the ``kv_cache`` input.
The direct operator capability binding includes these schemas and their write
aliases.
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec, QuantSpec

OP = "attention.mla_prolog"
HIDDEN = 5120
Q_LORA = 1280
KV_LORA = 512
HEAD_DIM = 512
DEFAULT_HEAD_NUM = 64
MAX_HEAD_NUM = 64
MIN_HEAD_NUM = 1
NOPE_DIM = 448
ROPE_DIM = 64
# Default cache geometry used by the numeric cases. kv_cache itself accepts any
# [P, B, 1, 512] with positive extents; the row width is fixed.
CACHE_PAGES = 22594
CACHE_ROWS = 128
MIN_T = 1
MAX_T = 65536
# cache_index (page, row) is int32 on the device side.
MAX_CACHE_EXTENT = 2 ** 31 - 1


def q_out_dim(q_head_num=DEFAULT_HEAD_NUM):
    """Q-B output channels (GEMM N) for one token and ``q_head_num`` heads."""
    return int(q_head_num) * HEAD_DIM


def w_qb_nz_shape(q_head_num=DEFAULT_HEAD_NUM):
    """FRACTAL_NZ shape of the INT8 Q-B weight for ``q_head_num`` heads."""
    return (q_out_dim(q_head_num) // 32, Q_LORA // 16, 16, 32)


def _head_num(value):
    """Reject head counts the kernel cannot represent (also rejects bool)."""
    if type(value) is not int or not MIN_HEAD_NUM <= value <= MAX_HEAD_NUM:
        raise ValueError(_HEAD_NUM_ERROR)
    return value


INPUT_NAMES = (
    "x", "w_qa", "w_qb", "w_kv", "norm_weight_qa", "norm_weight_kv",
    "rope_sin", "rope_cos", "cache_index", "kv_cache", "w_qb_dscale",
)
OUTPUT_NAMES = ("q_output", "qr")
# rms_norm_eps is a host-side FP32 scalar. The ACLNN attribute carries float64;
# the minimum is the smallest positive float32 normal so zero and negative
# values are rejected at the public boundary.
RMS_NORM_EPS_DEFAULT = 1.0e-6
RMS_NORM_EPS_MINIMUM = 1.1754943508222875e-38
RMS_NORM_EPS_MAXIMUM = 3.4028234663852886e38
_HEAD_NUM_ERROR = "q_head_num must be an integer in [1, 64]"
_W_QB_DSCALE_ERROR = (
    "w_qb_dscale is required: w_qb is INT8 and needs per-channel "
    "dequantization scales"
)
FUSION_OPS = (
    "dual_projection", "rms_norm", "dynamic_quantize",
    "quant_matmul", "partial_rope", "kv_cache_scatter",
)
# w_qb is an INT8 weight with one static BF16 scale per logical output channel.
# The other quantized operand is produced inside the fused chain, so it has no
# separate public Tensor binding.
QUANTIZATION = (
    (2, QuantSpec(
        scheme="symmetric", storage_dtype="int8", compute_dtype="int8",
        accumulator_dtype="int32", scale_dtype="bfloat16",
        granularity="channel", axis=(1,), physical_layout="NZ",
    )),
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def infer(arguments, layouts):
    """Validate metadata only; never read Tensor values or allocate outputs."""
    (x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv, rope_sin, rope_cos,
     cache_index, kv_cache, w_qb_dscale) = (
        arguments[name] for name in INPUT_NAMES
    )
    rms_norm_eps = arguments.get("rms_norm_eps", RMS_NORM_EPS_DEFAULT)
    if (type(rms_norm_eps) not in (int, float)
            or not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0):
        raise ValueError("rms_norm_eps must be finite and > 0")
    rms_norm_eps = float(rms_norm_eps)
    q_head_num = _head_num(arguments.get("q_head_num", DEFAULT_HEAD_NUM))
    if w_qb_dscale is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    t = int(x.shape[0]) if len(x.shape) == 2 else -1
    if t < MIN_T or t > MAX_T:
        raise ValueError(f"x must have shape [T, 5120] with T in [1, {MAX_T}]")
    expected = {
        "x": (t, HIDDEN),
        "w_qa": (Q_LORA, HIDDEN),
        "w_qb": w_qb_nz_shape(q_head_num),
        "w_kv": (KV_LORA, HIDDEN),
        "norm_weight_qa": (Q_LORA,),
        "norm_weight_kv": (KV_LORA,),
        "rope_sin": (t, 1, 1, ROPE_DIM),
        "rope_cos": (t, 1, 1, ROPE_DIM),
        "cache_index": (t, 2),
        "w_qb_dscale": (q_out_dim(q_head_num),),
    }
    tensors = {
        "x": x, "w_qa": w_qa, "w_qb": w_qb, "w_kv": w_kv,
        "norm_weight_qa": norm_weight_qa, "norm_weight_kv": norm_weight_kv,
        "rope_sin": rope_sin, "rope_cos": rope_cos,
        "cache_index": cache_index, "kv_cache": kv_cache,
        "w_qb_dscale": w_qb_dscale,
    }
    for name, shape in expected.items():
        if _shape(tensors[name]) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {_shape(tensors[name])}")
    # kv_cache is [P, B, 1, 512]: the caller picks the page count P and the
    # token slots per page B, the trailing 1 is the slot dim and the row width
    # stays the KV latent size. cache_index carries (page, row) as int32 in the
    # kernel, so both extents must fit an int32.
    cache_shape = _shape(tensors["kv_cache"])
    if (len(cache_shape) != 4 or cache_shape[2] != 1 or cache_shape[3] != KV_LORA
            or cache_shape[0] < 1 or cache_shape[1] < 1
            or cache_shape[0] > MAX_CACHE_EXTENT or cache_shape[1] > MAX_CACHE_EXTENT):
        raise ValueError(
            "kv_cache must have shape [P, B, 1, 512] with positive extents "
            f"<= {MAX_CACHE_EXTENT}, got {cache_shape}")
    dtypes = {
        "x": "bfloat16", "w_qa": "bfloat16", "w_qb": "int8",
        "w_kv": "bfloat16", "norm_weight_qa": "bfloat16",
        "norm_weight_kv": "bfloat16", "rope_sin": "float32",
        "rope_cos": "float32", "cache_index": "int32",
        "kv_cache": "bfloat16", "w_qb_dscale": "bfloat16",
    }
    for name, dtype in dtypes.items():
        if _dtype(tensors[name]) != dtype:
            raise ValueError(f"{name} requires {dtype}, got {_dtype(tensors[name])}")
    if layouts is not None:
        # w_qa/w_kv accept ND (default) or pre-packed NZ, but only as a pair:
        # the device entry runs one projection path per call. w_qb is always
        # INT8 FRACTAL_NZ; kv_cache is logically NCL but physically ND.
        expected_layouts = {name: "ND" for name in INPUT_NAMES}
        expected_layouts["w_qb"] = "NZ"
        for name, layout in expected_layouts.items():
            if name in layouts and layouts[name] != layout:
                raise ValueError(f"{name} requires {layout} physical layout")
        if "w_qa" in layouts or "w_kv" in layouts:
            w_qa_layout = layouts.get("w_qa", "ND")
            w_kv_layout = layouts.get("w_kv", "ND")
            if w_qa_layout not in ("ND", "NZ") or w_kv_layout not in ("ND", "NZ"):
                raise ValueError("w_qa and w_kv must be ND or NZ")
            if w_qa_layout != w_kv_layout:
                raise ValueError("w_qa and w_kv must use the same physical layout")
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec((t, q_head_num, HEAD_DIM), "bfloat16", x.device),
            OutputSpec((t, Q_LORA), "bfloat16", x.device),
        ),
        {
            "rms_norm_eps": rms_norm_eps,
            "q_head_num": q_head_num,
        },
        InferenceSpec(
            compute_dtype="bfloat16", accumulator_dtype="float32",
            quantization=QUANTIZATION, fusion_ops=FUSION_OPS,
            features=(
                ("normalization.kind", "rms"),
                ("normalization.affine", True),
            ),
        ),
    )


def validate_values(arguments):
    """Reject cache addresses and encoder values the native kernel cannot use.

    Large projection operands are not copied to the host here; the independent
    CPU cases and the standalone validation cover their finiteness. This hook
    checks only the small public Tensor values. ``cache_index`` is always read
    because the fused scatter is the only KV write path.
    """
    import torch

    x = arguments["x"]
    t = int(x.shape[0])
    if t < MIN_T or t > MAX_T:
        raise ValueError(f"T must be in [1, {MAX_T}]")
    cache_shape = arguments["kv_cache"].shape
    pages, rows = int(cache_shape[0]), int(cache_shape[1])
    cache_index = arguments["cache_index"].detach().cpu()
    if bool((cache_index[:, 0] < 0).any()) or bool((cache_index[:, 0] >= pages).any()):
        raise ValueError("cache page index is out of range")
    if bool((cache_index[:, 1] < 0).any()) or bool((cache_index[:, 1] >= rows).any()):
        raise ValueError("cache row index is out of range")
    if torch.unique(cache_index, dim=0).shape[0] != t:
        raise ValueError("cache_index must be unique within one call")
    sin = arguments["rope_sin"].detach().cpu().float().reshape(t, ROPE_DIM)
    cos = arguments["rope_cos"].detach().cpu().float().reshape(t, ROPE_DIM)
    if not torch.equal(cos[:, 0::2], cos[:, 1::2]):
        raise ValueError("rope_cos adjacent even/odd values must be equal")
    if not torch.equal(sin[:, 0::2], sin[:, 1::2]):
        raise ValueError("rope_sin adjacent even/odd values must be equal")
    if arguments["w_qb_dscale"] is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    scale = arguments["w_qb_dscale"].detach().cpu().float()
    if bool((scale < 0).any()):
        raise ValueError("w_qb_dscale must be non-negative")
    for name in ("norm_weight_qa", "norm_weight_kv", "rope_sin", "rope_cos",
                 "w_qb_dscale"):
        value = arguments[name].detach().cpu().float()
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")


def _arguments(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
               rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
               rms_norm_eps, q_head_num=DEFAULT_HEAD_NUM):
    return {
        "x": x, "w_qa": w_qa, "w_qb": w_qb, "w_kv": w_kv,
        "norm_weight_qa": norm_weight_qa, "norm_weight_kv": norm_weight_kv,
        "rope_sin": rope_sin, "rope_cos": rope_cos,
        "cache_index": cache_index, "kv_cache": kv_cache,
        "w_qb_dscale": w_qb_dscale,
        "rms_norm_eps": rms_norm_eps, "q_head_num": q_head_num,
    }


def _check_out(out, qr_out, x, q_head_num=DEFAULT_HEAD_NUM):
    import torch
    q_head_num = _head_num(q_head_num)
    t = int(x.shape[0])
    if (tuple(out.shape) != (t, q_head_num, HEAD_DIM)
            or out.dtype != torch.bfloat16 or out.device != x.device):
        raise ValueError(
            "q_output must be bfloat16 [T,%d,512] on the input device"
            % q_head_num)
    if (tuple(qr_out.shape) != (t, Q_LORA)
            or qr_out.dtype != torch.bfloat16 or qr_out.device != x.device):
        raise ValueError(
            "qr must be bfloat16 [T,1280] on the input device")


def _impl(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
          rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
          out=None, qr_out=None, *, rms_norm_eps=RMS_NORM_EPS_DEFAULT,
          q_head_num=DEFAULT_HEAD_NUM, backend=None, kernel_id=None):
    """Eager dispatch shared by the functional and out torch declarations.

    The kernel always scatters the computed KV rows into ``kv_cache`` and
    returns ``(q_output, qr)``. ``w_qb_dscale`` is rejected here when ``None``
    so direct Torch callers get the same contract error as the public facade.
    """
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    if w_qb_dscale is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    arguments = _arguments(
        x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
        rms_norm_eps, q_head_num)
    validate_values(arguments)
    invocation = infer(arguments, None)
    if out is None:
        out = allocate_output(invocation.outputs[0])
    if qr_out is None:
        qr_out = allocate_output(invocation.outputs[1])
    _check_out(out, qr_out, x, q_head_num)
    tensors = invocation.inputs + (out, qr_out)
    request = build_signature(
        OP, tensors, inference=invocation.inference,
        specializations={"tensor_contract": "supported"})
    decision = dispatch(
        request, current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(decision.kernel_id, *tensors, **invocation.attributes)
    return out, qr_out


def _mla_prolog(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
                *, rms_norm_eps=RMS_NORM_EPS_DEFAULT,
                q_head_num=DEFAULT_HEAD_NUM,
                backend=None, kernel_id=None):
    return _impl(
        x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
        rms_norm_eps=rms_norm_eps, q_head_num=q_head_num,
        backend=backend, kernel_id=kernel_id)


def _mla_prolog_out(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                    rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
                    q_output, qr, *, rms_norm_eps=RMS_NORM_EPS_DEFAULT,
                    q_head_num=DEFAULT_HEAD_NUM,
                    backend=None, kernel_id=None):
    _impl(
        x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
        out=q_output, qr_out=qr, rms_norm_eps=rms_norm_eps,
        q_head_num=q_head_num, backend=backend, kernel_id=kernel_id)


def _mla_prolog_meta(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                     rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
                     *, rms_norm_eps=RMS_NORM_EPS_DEFAULT,
                     q_head_num=DEFAULT_HEAD_NUM,
                     backend=None, kernel_id=None):
    import torch
    arguments = _arguments(
        x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
        rms_norm_eps, q_head_num)
    invocation = infer(arguments, None)
    return tuple(
        torch.empty(specification.shape,
                    dtype=getattr(torch, specification.dtype), device=x.device)
        for specification in invocation.outputs)


def _mla_prolog_out_meta(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                         rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
                         q_output, qr, *, rms_norm_eps=RMS_NORM_EPS_DEFAULT,
                         q_head_num=DEFAULT_HEAD_NUM,
                         backend=None, kernel_id=None):
    _check_out(q_output, qr, x, q_head_num)
    return None


def torch_declarations():
    """Rich Torch declarations; kv_cache is an in-place public side effect.

    The kernel always updates the addressed cache rows and returns the pair
    ``(q_output, qr)``. ``w_qb_dscale`` is a positional Torch input because
    ``torch.library.custom_op`` cannot represent keyword-only Tensors, even
    though the public Python facade exposes it as keyword-only.
    """
    from flashinfer.jit.torch_library import AscendCOp

    inputs = (
        "Tensor x, Tensor w_qa, Tensor w_qb, Tensor w_kv, "
        "Tensor norm_weight_qa, Tensor norm_weight_kv, "
        "Tensor rope_sin, Tensor rope_cos, Tensor cache_index, "
        "Tensor(a!) kv_cache, Tensor w_qb_dscale"
    )
    options = ("*, float rms_norm_eps=1e-6, int q_head_num=64, "
               "str? backend=None, str? kernel_id=None")
    return (
        AscendCOp(
            "flashinfer::mla_prolog",
            "(%s, %s) -> (Tensor, Tensor)" % (inputs, options),
            _mla_prolog,
            _mla_prolog_meta,
            ("kv_cache",),
        ),
        AscendCOp(
            "flashinfer::mla_prolog_out",
            "(%s, Tensor(b!) q_output, Tensor(c!) qr, %s) -> ()"
            % (inputs, options),
            _mla_prolog_out,
            _mla_prolog_out_meta,
            ("kv_cache", "q_output", "qr"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mla_prolog",
    domain="attention",
    op=OP,
    public_entry="flashinfer.attention.mla_prolog:mla_prolog",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    description=(
        "DS4.1 MLA prolog fusion with fixed HIDDEN=5120, Q_LORA=1280, "
        "KV_LORA=512, HEAD_DIM=512, D_NOPE=448 and D_ROPE=64, and a local "
        "Q head count q_head_num in [1,64] (default 64) for TP sharding. "
        "Returns q_output[T,q_head_num,512] and the unsharded "
        "qr[T,1280] = q_norm(wq_a(x)). The fused kernel always scatters the "
        "computed BF16 RMSNorm+partial-RoPE row into the kv_cache rows "
        "addressed by cache_index[T,2]; unaddressed rows are sentinels and "
        "there is no fresh kv output. w_qa is [1280,5120] BF16 and w_kv is "
        "[512,5120] BF16, each ND or pre-packed NZ; w_qb is "
        "[q_head_num*16,80,16,32] INT8 NZ and w_qb_dscale is [q_head_num*512]; "
        "w_qb_dscale is required even "
        "though the Python entry keeps an optional None default. "
        "rms_norm_eps (default 1e-6) parameterizes both RMSNorm branches and "
        "must be finite and > 0. BF16 materialization points and INT8 dynamic "
        "quantization are frozen. T is in [1,65536] and each call is one "
        "launch. The public torch declaration lists kv_cache as a mutated "
        "argument. Graph capture is not declared."
    ),
)
