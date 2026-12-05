"""Logical contract for the prequantized attention epilogue."""

from flashinfer.operators.definition import OperatorDefinition


OPERATOR = OperatorDefinition(
    name="attn_epilogue",
    domain="attention",
    op="attention.attn_epilogue",
    description=(
        "MXFP8 attention epilogue for grouped attention outputs. Applies the "
        "inverse tail RoPE, quantizes the (T, NG * 8, 512) BF16 activation to "
        "E4M3FN with E8M0 group scales, runs the grouped MXFP8 GEMM against WoA "
        "into NG * 1024 columns, requantizes that result, and runs the second "
        "MXFP8 GEMM against WoB into 5120 columns. Returns the (T, 5120) BF16 "
        "output."
    ),
)
