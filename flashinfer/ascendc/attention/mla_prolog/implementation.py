"""Ascend C declaration for attention.mla_prolog.

The public tensor contract is the fused DS4.1 chain: both projections, both
RMSNorm branches, dynamic INT8 quantization, the quantized Q-B GEMM, partial
RoPE, and an in-place scatter of the KV row into ``kv_cache``. The device entry
``fi_mla_prolog`` reconstructs the CATLASS ``UnifiedMlaPrologKernel`` Params
from host tiling; host tiling supplies workspace offsets and the hardware sync
address. A3 / arch22 / Ascend910C only.
"""

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.operators.attention.mla_prolog.operator import (
    DEFAULT_HEAD_NUM,
    FUSION_OPS,
    HEAD_DIM,
    MAX_HEAD_NUM,
    MIN_HEAD_NUM,
    MAX_CACHE_EXTENT,
    MAX_T,
    OPERATOR,
    QUANTIZATION,
    RMS_NORM_EPS_DEFAULT,
    RMS_NORM_EPS_MAXIMUM,
    RMS_NORM_EPS_MINIMUM,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase, FeatureConstraint, ShapeRange
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import (
    BuildDependency,
    CATLASS_REVISION,
    ShapeConstraint,
    TensorParameter,
)
from .runner import make_runner

KERNEL_ID = "ascendc/attention/mla_prolog/catlass/op_package/Ascend910C"
OP = "attention.mla_prolog"

# Inputs followed by the two fresh outputs (q_output, qr), in NativeBinding
# order. w_qb_dscale is the final input because the public facade exposes it as
# keyword-only.
DTYPE_SIGNATURE = (
    "bfloat16", "bfloat16", "int8", "bfloat16", "bfloat16", "bfloat16",
    "float32", "float32", "int32", "bfloat16", "bfloat16",
    "bfloat16", "bfloat16",
)


def _tensor(name, role, dtype, shape, *, physical_layouts=("ND",)):
    return TensorParameter(
        name=name, role=role, dtype=dtype, shape=shape,
        physical_layouts=physical_layouts,
    )


IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    name="catlass",
    support=Support(
        soc_models=("Ascend910C",),
        dtypes=("bfloat16", "int8", "float32", "int32"),
        physical_layouts=("ND", "NZ"),
        shape_ranges=(
            ShapeRange(name="T", tensor_index=0, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="T", tensor_index=6, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="T", tensor_index=7, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="T", tensor_index=8, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="T", tensor_index=11, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="T", tensor_index=12, axis=0, minimum=1, maximum=MAX_T),
            ShapeRange(name="PAGES", tensor_index=9, axis=0,
                       minimum=1, maximum=MAX_CACHE_EXTENT),
            ShapeRange(name="ROWS", tensor_index=9, axis=1,
                       minimum=1, maximum=MAX_CACHE_EXTENT),
            # Local Q head count for TP sharding (head_dim is fixed at 512).
            ShapeRange(name="q_head_num", tensor_index=11, axis=1,
                       minimum=MIN_HEAD_NUM, maximum=MAX_HEAD_NUM),
            # w_qb is [q_head_num*16, 80, 16, 32] NZ and w_qb_dscale is
            # [q_head_num*512]; the exact product relationship is enforced by
            # infer() and the host tiler, not expressible as a linear range.
            ShapeRange(name="q_head_num*16", tensor_index=2, axis=0,
                       minimum=MIN_HEAD_NUM * 16, maximum=MAX_HEAD_NUM * 16),
            ShapeRange(name="q_head_num*512", tensor_index=10, axis=0,
                       minimum=MIN_HEAD_NUM * HEAD_DIM,
                       maximum=MAX_HEAD_NUM * HEAD_DIM),
        ),
        cases=(CapabilityCase(
            name="a3_bf16_fixed_chain",
            dtype_signatures=(DTYPE_SIGNATURE,),
            compute_dtypes=("bfloat16",),
            accumulator_dtypes=("float32",),
            quantization=QUANTIZATION,
            fusion_ops=FUSION_OPS,
            features=(
                FeatureConstraint("normalization.kind", ("rms",)),
                FeatureConstraint("normalization.affine", (True,)),
            ),
        ),),
    ),
    build=BuildConfig(
        device="op_kernel/mla_prolog.cpp",
        host=("op_host/mla_prolog_def.cpp",),
        op_type="FiMlaProlog",
        tiling="MlaPrologTiling",
        includes=("include", "op_kernel", "op_host"),
        cmake="CMakeLists.txt",
        implementation="catlass",
        dependencies=(
            BuildDependency(name="catlass", revision=CATLASS_REVISION),
        ),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        link_options=("-lascendcl",),
        workspace_bytes="dynamic",
        device_entry="fi_mla_prolog",
        host_entry="aclnnFiMlaProlog",
        launch_abi="aclnn.mla_prolog.v2",
        package_vendor="flashinfer_mla_prolog",
        recipe_id="mla_prolog",
    ),
    binding=NativeBinding(
        tensors=(
            _tensor("x", "input", "bfloat16", ("T", 5120)),
            # Logical [N, K]; ND by default, or FRACTAL_NZ storage (same
            # logical shape) when the caller pre-packs the weights.
            _tensor("w_qa", "input", "bfloat16", (1280, 5120),
                    physical_layouts=("ND", "NZ")),
            # NZ [q_head_num*16, 80, 16, 32] INT8; N = q_head_num*512.
            _tensor("w_qb", "input", "int8", ("QH16", 80, 16, 32),
                    physical_layouts=("NZ",)),
            _tensor("w_kv", "input", "bfloat16", (512, 5120),
                    physical_layouts=("ND", "NZ")),
            _tensor("norm_weight_qa", "input", "bfloat16", (1280,)),
            _tensor("norm_weight_kv", "input", "bfloat16", (512,)),
            _tensor("rope_sin", "input", "float32", ("T", 1, 1, 64)),
            _tensor("rope_cos", "input", "float32", ("T", 1, 1, 64)),
            _tensor("cache_index", "input", "int32", ("T", 2)),
            # The kernel writes the addressed rows of this input in place.
            # [P, B, 1, 512]: both leading extents are caller-chosen.
            _tensor("kv_cache", "input", "bfloat16", ("PAGES", "ROWS", 1, 512)),
            # Required per-output-channel dequantization scale for the INT8
            # w_qb; keyword-only in the public facade, last in the native ABI.
            _tensor("w_qb_dscale", "input", "bfloat16", ("QH512",)),
            _tensor("q_output", "output", "bfloat16", ("T", "H", 512)),
            # Required second output: BF16 q_norm(wq_a(x)); the kernel writes
            # the same normBf16 row it already materializes for quantization.
            _tensor("qr", "output", "bfloat16", ("T", 1280)),
        ),
        dimensions=(
            ShapeConstraint(name="T", minimum=1, maximum=MAX_T),
            # kv_cache page count and token slots per page: any positive extent
            # the int32 cache_index can address.
            ShapeConstraint(name="PAGES", minimum=1, maximum=MAX_CACHE_EXTENT),
            ShapeConstraint(name="ROWS", minimum=1, maximum=MAX_CACHE_EXTENT),
            ShapeConstraint(name="H", minimum=MIN_HEAD_NUM,
                            maximum=MAX_HEAD_NUM),
            # Symbols used by the dynamically shaped Q-B weight tensors; the
            # exact headNum linkage is enforced by infer() and host tiling.
            ShapeConstraint(name="QH16", minimum=MIN_HEAD_NUM * 16,
                            maximum=MAX_HEAD_NUM * 16, multiple_of=16),
            ShapeConstraint(name="QH512", minimum=MIN_HEAD_NUM * HEAD_DIM,
                            maximum=MAX_HEAD_NUM * HEAD_DIM,
                            multiple_of=HEAD_DIM),
        ),
        dtype_signatures=(DTYPE_SIGNATURE,),
        attributes=(
            AttributeParameter(
                "rms_norm_eps", "float64", RMS_NORM_EPS_DEFAULT,
                RMS_NORM_EPS_MINIMUM, RMS_NORM_EPS_MAXIMUM),
            # Local Q head count; the host tiler validates 1..64 and threads it
            # through the tiling payload (no new kernel scalar argument).
            AttributeParameter(
                "q_head_num", "int64", DEFAULT_HEAD_NUM,
                MIN_HEAD_NUM, MAX_HEAD_NUM),
        ),
    ),
    runner_factory=make_runner,
    # Declared bound at T=MAX_T for 24 AIC, from the kernel's workspace
    # layout (3 splits * (1280 + 512) * 4 B per token + the QMM ring, about
    # 1.42 GiB at 65536); the exact size is host-computed per call.
    workspace_bound=1536 * 1024 * 1024,
    allow_jit_fallback=False,
)

IMPLEMENTATIONS = (IMPLEMENTATION,)
NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind
