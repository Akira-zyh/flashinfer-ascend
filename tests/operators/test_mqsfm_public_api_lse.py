"""公开 API 的可选 lse 输出验证（Ascend950 NPU）。

公开入口 ``flashinfer.mixed_quant_sparse_flash_mla(...)``（只暴露 SWA + CSA）：
- 默认（return_softmax_lse=False）只返回 out；
- 显式 return_softmax_lse=True 返回 (out, lse)，lse 形状 [s_q, h_q] fp32。

quant_mode / rope_head_dim / topk_value_mode / ori_sparse_indices /
ori_topk_length / metadata 已从对外接口去除，由内部以固定值注入。
"""
import os

import pytest
import torch

from tests.operators.test_key_scenarios_coverage import build_case

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"

# 这些常量/内部参数已不在公开 API 中；build_case 仍会产出它们，调用时剔除。
_REMOVED_OPTIONS = ("quant_mode", "rope_head_dim", "topk_value_mode")


def _call(api, args, options, *, want_lse):
    opts = {k: v for k, v in options.items() if k not in _REMOVED_OPTIONS}
    return api(
        args[0],
        ori_kv=args[1], cmp_kv=args[2],
        cmp_sparse_indices=args[4],
        ori_block_table=args[5], cmp_block_table=args[6],
        cu_seqlens_q=args[7], cu_seqlens_ori_kv=args[8], cu_seqlens_cmp_kv=args[9],
        seqused_q=args[10], seqused_ori_kv=args[11], seqused_cmp_kv=args[12],
        cmp_residual_kv=args[13], cmp_topk_length=args[15],
        sinks=args[16],
        return_softmax_lse=want_lse,
        **opts,
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("T,mode,ori_mask", [
    (4, "swa_dsa", 4),      # decode / CSA
    (65, "swa_dsa", 4),     # prefill / CSA
    (4, "swa", 4),          # SWA
])
def test_public_api_returns_out_and_lse(T, mode, ori_mask, monkeypatch):
    import flashinfer
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, ctx = build_case(
        device, torch.bfloat16, T, 128, 2 if mode == "swa_dsa" else 1,
        mode, ori_mask, 3 if mode == "swa_dsa" else 0)
    api = flashinfer.mixed_quant_sparse_flash_mla

    # 默认：只返回 out
    out_default = _call(api, args, options, want_lse=False)
    torch.npu.synchronize()
    assert isinstance(out_default, torch.Tensor), "默认必须只返回 out（Tensor）"

    # 显式请求：返回 (out, lse)
    result = _call(api, args, options, want_lse=True)
    torch.npu.synchronize()
    assert isinstance(result, (tuple, list)) and len(result) == 2, \
        "return_softmax_lse=True 必须返回 (out, lse)"
    out, lse = result
    assert tuple(out.shape) == tuple(out_default.shape) == tuple(args[0].shape)
    assert torch.equal(out, out_default), "开关 lse 不应改变 out 数值"
    heads = int(args[0].shape[1])
    assert tuple(lse.shape) == (T, heads), f"lse {tuple(lse.shape)} != {(T, heads)}"
    assert lse.dtype == torch.float32
    assert bool(torch.isfinite(lse).all().item())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_public_api_rejects_removed_options(monkeypatch):
    """被去除的 6 个参数不再被公开 API 接受。"""
    import inspect
    import flashinfer
    params = inspect.signature(flashinfer.mixed_quant_sparse_flash_mla).parameters
    for name in (
        "quant_mode", "rope_head_dim", "topk_value_mode",
        "ori_sparse_indices", "ori_topk_length", "metadata",
    ):
        assert name not in params, name
