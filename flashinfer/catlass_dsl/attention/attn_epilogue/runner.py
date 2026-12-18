"""Compile and submit the attention epilogue on the calling TorchNPU stream."""

from flashinfer import config


def _load_run():
    try:
        from .attn_epilogue import run
    except ModuleNotFoundError as error:
        if error.name != "catlass":
            raise
        raise RuntimeError(
            "CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra."
        ) from error
    return run


def _device_scope(x):
    import torch

    return torch.npu.device(x.device)


class CatlassDslAttnEpilogueRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(self, x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        run = _load_run()
        if x.device.type != "npu":
            raise ValueError("Attention epilogue requires NPU inputs")
        with _device_scope(x):
            return run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
