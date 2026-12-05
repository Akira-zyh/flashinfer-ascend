"""Ascend950 MXFP8 attention epilogue using the CATLASS DSL JIT compiler."""

from flashinfer.operators.attention.attn_epilogue.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassDslAttnEpilogueRunner


_KERNEL_ID = "catlass_dsl/attention/attn_epilogue/Ascend950"
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/operators/test_attn_epilogue.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment=(
        "Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; "
        "CANN 9.3.0; CATLASS Python 2.3.0"
    ),
    strategy="none",
    tensor_metadata=(
        ("x", (96, 64, 512), ("bfloat16",)),
        ("woa", (8192, 4096), ("float8_e4m3fn",)),
        ("wob", (5120, 8192), ("float8_e4m3fn",)),
        ("descale_woa", (8192, 128), ("float8_e8m0fnu",)),
        ("descale_wob", (5120, 256), ("float8_e8m0fnu",)),
        ("rope_sin", (96, 64), ("float32",)),
        ("rope_cos", (96, 64), ("float32",)),
    ),
)


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "float32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
    source=PythonKernel(file="attn_epilogue.py", language="catlass_dsl"),
    runner_factory=CatlassDslAttnEpilogueRunner,
)
