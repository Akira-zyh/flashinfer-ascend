"""mqsfm 场景覆盖 + lse 对齐（Ascend950 NPU）。

覆盖要替换的 FlashMLA 三段组合中 mqsfm 负责的三种场景形态：
  * decode  ：小 T、右对齐滑窗（ori_mask_mode=4）、压缩侧 topk；
  * prefill ：大 T、rolling/HCA 路径；
  * draft   ：DSpark 非因果 SWA（ori_mask_mode=0 全量可见，无压缩侧窗口叠加）。

并验证本次接口调整的 lse 契约：return_softmax_lse=True 时返回 [T, heads]
fp32（与 FlashMLA decode/prefill 的 [s_q,h_q] 对齐），数值为含 sink 的标准
log-sum-exp（全空 KV 时 lse 应等于 sink）。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K
from tests.operators.test_key_scenarios_coverage import build_case

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"

# (name, T, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode)
SCENARIOS = (
    ("decode_swa_dsa", 4, 2, "swa_dsa", 4, 3),
    ("prefill_swa_dsa", 65, 2, "swa_dsa", 4, 3),
    ("draft_noncausal_swa", 4, 1, "swa", 0, 0),
)


def _run(device, T, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode, *, want_lse=True):
    args, options, ctx = build_case(
        device, torch.bfloat16, T, 128, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode)
    runner = get_global_registry().get(KERNEL_ID).runner
    options = dict(options)
    options["return_softmax_lse"] = want_lse
    out, lse = runner(*args, **options)
    torch.npu.synchronize()
    return args, options, ctx, out, lse


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "name,T,cmp_ratio,mode,ori_mask_mode,cmp_mask_mode",
    SCENARIOS, ids=[s[0] for s in SCENARIOS],
)
def test_scenario_output_and_lse_shape(name, T, cmp_ratio, mode, ori_mask_mode,
                                        cmp_mask_mode, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, ctx, out, lse = _run(
        device, T, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode, want_lse=True)

    q = args[0]
    heads = int(q.shape[1])
    # 输出形状不变；lse 归一到 [T, heads]，与 FlashMLA [s_q,h_q] 对齐。
    assert tuple(out.shape) == tuple(q.shape)
    assert out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all().item())
    assert tuple(lse.shape) == (T, heads), f"{name}: lse shape {tuple(lse.shape)} != {(T, heads)}"
    assert lse.dtype == torch.float32
    assert bool(torch.isfinite(lse).all().item()), f"{name}: lse 含 NaN/Inf"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_draft_mode0_ignores_window_cache_key(monkeypatch):
    """mode=0 下不同窗口值应产生相同 lse/out（窗口被忽略，不污染 plan）。"""
    import copy
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, ctx = build_case(
        device, torch.bfloat16, 4, 128, 1, "swa", 0, 0)
    runner = get_global_registry().get(KERNEL_ID).runner
    options = dict(options, return_softmax_lse=True)

    out1, lse1 = runner(*args, **options)
    torch.npu.synchronize()
    # 传入一个“本不该生效”的窗口值；mode=0 必须忽略它。
    args_b = list(args)
    o2 = dict(options, ori_win_left=7, ori_win_right=3)
    out2, lse2 = runner(*args_b, **o2)
    torch.npu.synchronize()
    assert torch.equal(out1, out2), "mode=0 下不同窗口值改变了输出"
    assert torch.equal(lse1, lse2), "mode=0 下不同窗口值改变了 lse"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_lse_equals_sink_when_all_kv_empty(monkeypatch):
    """全空 KV 短路：lse 应等于 sink（log-sum-exp 只剩 sink 项）。"""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    T, heads = 4, 64
    q = torch.randn((T, heads, 512), dtype=torch.bfloat16, device=device)
    sinks = torch.randn((heads,), dtype=torch.float32, device=device)
    ori_kv = torch.zeros((1, 128, 1, 528), dtype=torch.uint8, device=device)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    used = torch.zeros((1,), dtype=torch.int32, device=device)
    bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    args = (q, ori_kv, None, None, None, bt, None,
            cu_q, None, None, None, used, None,
            None, None, None, sinks, None)
    options = dict(
        quant_mode=1, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
        ori_win_left=-1, ori_win_right=-1, layout_q="TND", layout_kv="PA_BBND",
        softmax_scale=None, rope_head_dim=64, topk_value_mode=1,
        return_softmax_lse=True,
    )
    runner = get_global_registry().get(KERNEL_ID).runner
    out, lse = runner(*args, **options)
    torch.npu.synchronize()
    assert tuple(lse.shape) == (T, heads)
    assert torch.allclose(lse, sinks.unsqueeze(0).expand(T, heads), atol=1e-5), \
        "全空 KV 的 lse 应等于 sink"
    assert bool(torch.equal(out, torch.zeros_like(out)))
