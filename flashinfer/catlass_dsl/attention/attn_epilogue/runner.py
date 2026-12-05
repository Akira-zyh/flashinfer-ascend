"""Compile and submit the attention epilogue on the calling TorchNPU stream."""

from flashinfer import config


class CatlassDslAttnEpilogueRunner:
    def __init__(self, _descriptor):
        self._prepared = None

    @staticmethod
    def _same_inputs(expected, actual):
        return len(expected) == len(actual) and all(
            left is right
            for left, right in zip(expected, actual)
        )

    def prepare(self, x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
        """Compile and bind one fixed input set outside graph capture."""
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from .attn_epilogue import prepare_attn_epilogue
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra."
            ) from error

        import torch

        if x.device.type != "npu":
            raise ValueError("Attention epilogue requires NPU inputs")
        with torch.npu.device(x.device):
            self._prepared = prepare_attn_epilogue(
                x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos
            )
        return self._prepared

    def __call__(self, x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from .attn_epilogue import run
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra."
            ) from error

        import torch
        import torch_npu

        if x.device.type != "npu":
            raise ValueError("Attention epilogue requires NPU inputs")
        with torch.npu.device(x.device):
            inputs = (x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
            if torch_npu.npu.is_current_stream_capturing():
                if (
                    self._prepared is None
                    or not self._same_inputs(self._prepared.inputs, inputs)
                ):
                    raise RuntimeError(
                        "attention epilogue must be prepared with the captured input "
                        "tensors before graph capture"
                    )
                return self._prepared.run()
            if (
                self._prepared is not None
                and self._same_inputs(self._prepared.inputs, inputs)
            ):
                return self._prepared.run()
            return run(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
