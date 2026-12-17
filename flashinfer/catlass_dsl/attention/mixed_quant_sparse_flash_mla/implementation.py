"""Ascend950 mixed-quantized sparse MLA using the CATLASS JIT compiler."""

from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.operator import (
    OPERATOR,
)
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    PythonKernel,
    Support,
)
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec, ShapeRange

from .runner import CatlassMixedQuantSparseFlashMlaRunner


_KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/operators/test_catlass_mqsfm.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment=(
        "Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; "
        "CANN 9.3.0; CATLASS Python 2.3.0"
    ),
    strategy="none",
    tensor_metadata=(
        ("q", (32, 64, 512), ("bfloat16", "float16")),
        ("ori_kv", (16, 128, 1, 528), ("uint8",)),
        ("cmp_kv", (8, 128, 1, 288), ("uint8",)),
        ("cmp_sparse_indices", (32, 512), ("int32",)),
        ("ori_block_table", (8, 64), ("int32",)),
        ("cmp_block_table", (8, 32), ("int32",)),
        ("cu_seqlens_q", (9,), ("int32",)),
        ("seqused_q", (8,), ("int32",)),
        ("seqused_ori_kv", (8,), ("int32",)),
        ("seqused_cmp_kv", (8,), ("int32",)),
        ("sinks", (64,), ("float32",)),
    ),
)


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        # q 同时支持 TND [T,N1,D] 与 BSND [B,S1,N1,D]，用负轴定位 N1/D，
        # 避免按 TND 的正轴把 BSND 的 S1 当 Heads、N1 当 D 而误拒。
        shape_ranges=(
            ShapeRange("Tokens", 0, -3, 1, 16384),
            ShapeRange("Heads", 0, -2, 1, 128),
            ShapeRange("D", 0, -1, 512, 512),
        ),
        dtypes=("bfloat16", "float16", "uint8", "int32", "float32", "none"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassMixedQuantSparseFlashMlaRunner,
)
