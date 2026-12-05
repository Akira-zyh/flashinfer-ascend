"""Compile and submit the attention epilogue on the calling TorchNPU stream."""

from flashinfer import config


class CatlassDslAttnEpilogueRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(
        self,
        x,
        woa,
        wob,
        descale_woa,
        descale_wob,
        rope_sin,
        rope_cos,
        out,
    ):
        import torch

        # Imported here, not module scope: metadata-only discovery must not pull
        # in torch or the CATLASS DSL compiler.
        try:
            from . import kernels
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra."
            ) from error

        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        if x.device.type != "npu":
            raise ValueError("Attention epilogue requires NPU inputs")
        with torch.npu.device(x.device):
            kernels.run(
                x,
                woa,
                wob,
                descale_woa,
                descale_wob,
                rope_sin,
                rope_cos,
                out,
            )
