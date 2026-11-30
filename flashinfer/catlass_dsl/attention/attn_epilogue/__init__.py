"""CATLASS DSL attention epilogue for Ascend 950DT.

``run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)`` maps
``(T, NG * 8 * 512)`` activations to ``(T, 5120)`` through inverse RoPE, the
MXFP8 ``WoA`` GEMM, the output quantize and the MXFP8 ``WoB`` GEMM.
"""
from .attn_epilogue import run

__all__ = ["run"]
