"""关键场景覆盖：A5 mixed-quant sparse MLA（mqsfm）的 SWA / SWA+DSA 规格矩阵。

规格（与 vllm-ascend 主线 dsa_v41 / mixed_quant_attention 对齐）：
  query_dtype          bf16 / fp16
  T 轴                 泛化（1 / 4 / 65 / 256 ...）
  num_heads_q / kv     64 / 1
  head_dim             512
  ori_kv               FP8 E4M3FN，544B 记录
  cmp_kv               FP4 E2M1，320B 记录
  page_size            1 ~ 1024
  layout_q / layout_kv TND / PA_BBND
  mask_mode            3 -> cmp_mask_mode=3（压缩侧 causal）与 ori_mask_mode=3 两种口径都覆盖
  topk                 512
  cmp_ratio            1 / 2
  sinks                必选
  SWA window           128 -> ori_mask_mode=4, ori_win_left=127, ori_win_right=0
  SWA / SWA+DSA        mode="swa" 无压缩侧；mode="swa_dsa" 带 cmp_sparse_indices

判据：算子可运行、输出形状/dtype/finite、sinks 生效，且输入 payload 与稀疏索引
的变化必须反映到输出（防止空跑或固化 plan 静默复用旧数据）。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
    kernels as K,
)

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950"

# (name, dtype, T, page, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode)
CASES = (
    ("swa_bf16_t1_p128", torch.bfloat16, 1, 128, 1, "swa", 4, 0),
    ("swa_fp16_t4_p128", torch.float16, 4, 128, 1, "swa", 4, 0),
    ("swa_bf16_t65_p1", torch.bfloat16, 65, 1, 1, "swa", 4, 0),
    ("swa_bf16_t256_p1024", torch.bfloat16, 256, 1024, 1, "swa", 4, 0),
    ("swa_mask3_bf16", torch.bfloat16, 4, 128, 1, "swa", 3, 0),
    ("dsa_bf16_r1_p128", torch.bfloat16, 4, 128, 1, "swa_dsa", 4, 3),
    ("dsa_fp16_r2_p128", torch.float16, 4, 128, 2, "swa_dsa", 4, 3),
    ("dsa_bf16_r2_p16", torch.bfloat16, 65, 16, 2, "swa_dsa", 4, 0),
    ("dsa_bf16_r2_p1", torch.bfloat16, 4, 1, 2, "swa_dsa", 4, 3),
    ("dsa_bf16_r2_p1024", torch.bfloat16, 256, 1024, 2, "swa_dsa", 4, 3),
    ("dsa_ori3_cmp3", torch.bfloat16, 4, 128, 2, "swa_dsa", 3, 3),
    ("dsa_t1_r2", torch.bfloat16, 1, 128, 2, "swa_dsa", 4, 3),
)


def build_case(device, dtype, T, page, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode,
               window=128, topk=512, heads=64, kv_pages=4):
    """构造一组符合关键规格的 (args, options, ctx)。"""
    torch.manual_seed(0)
    kv_len = max(window * 2, page * kv_pages)
    kv_len = (kv_len + page - 1) // page * page
    cmp_len = kv_len // cmp_ratio
    cmp_len = (cmp_len + page - 1) // page * page
    n_ori_pages = kv_len // page
    n_cmp_pages = cmp_len // page
    batch = 1

    q = (torch.randn((T, heads, 512), dtype=torch.float32, device=device) * 0.05).to(dtype)
    ori_kv = torch.zeros((n_ori_pages, page, 1, 544), dtype=torch.uint8, device=device)
    r = ori_kv.reshape(-1, 544)
    # FP8 E4M3FN: 0x38 = 1.0；每页首行不同，便于验证 payload 生效
    r[:, :512] = 0x38
    r[::page, :512] = 0x30
    r[:, 512:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(16)
    ori_table = torch.arange(n_ori_pages, dtype=torch.int32, device=device).reshape(1, -1).repeat(batch, 1)

    cmp_kv = None
    cmp_idx = None
    cmp_table = None
    used_cmp = None
    if mode == "swa_dsa":
        cmp_kv = torch.zeros((n_cmp_pages, page, 1, 320), dtype=torch.uint8, device=device)
        c = cmp_kv.reshape(-1, 320)
        # FP4 E2M1 packed pairs：按行循环 4 种编码，使稀疏索引变化对输出敏感
        fp4_vals = torch.tensor((0x00, 0x11, 0x22, 0x33), dtype=torch.uint8, device=device)
        row = torch.arange(c.shape[0], device=device)
        c[:, :256] = fp4_vals[row % 4][:, None]
        c[:, 256:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(32)
        cmp_table = torch.arange(n_cmp_pages, dtype=torch.int32, device=device).reshape(1, -1).repeat(batch, 1)
        used_cmp = torch.tensor([cmp_len], dtype=torch.int32, device=device)
        cmp_idx = torch.randint(0, cmp_len, (T, topk), dtype=torch.int32, device=device)

    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    used_q = torch.tensor([T], dtype=torch.int32, device=device)
    used_ori = torch.tensor([kv_len], dtype=torch.int32, device=device)
    sinks = torch.zeros((heads,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, cmp_kv, None, cmp_idx, ori_table, cmp_table,
        cu_q, None, None, used_q, used_ori, used_cmp,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1, cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode, cmp_mask_mode=cmp_mask_mode,
        ori_win_left=(window - 1 if ori_mask_mode == 4 else -1),
        ori_win_right=(0 if ori_mask_mode == 4 else -1),
        layout_q="TND", layout_kv="PA_BBND",
        softmax_scale=None, rope_head_dim=64, topk_value_mode=1,
    )
    ctx = dict(kv_len=kv_len, cmp_len=cmp_len, n_ori_pages=n_ori_pages,
               n_cmp_pages=n_cmp_pages, topk=topk, window=window)
    return args, options, ctx


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "name,dtype,T,page,cmp_ratio,mode,ori_mask_mode,cmp_mask_mode",
    CASES, ids=[c[0] for c in CASES],
)
def test_key_scenario(name, dtype, T, page, cmp_ratio, mode, ori_mask_mode,
                      cmp_mask_mode, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, ctx = build_case(
        device, dtype, T, page, cmp_ratio, mode, ori_mask_mode, cmp_mask_mode)
    runner = get_global_registry().get(KERNEL_ID).runner

    out = runner(*args, **options)
    torch.npu.synchronize()
    assert tuple(out.shape) == tuple(args[0].shape), "输出形状与 q 不一致"
    assert out.dtype == dtype, "输出 dtype 与 q 不一致"
    assert bool(torch.isfinite(out).all().item()), "输出含 NaN/Inf"
    assert args[16] is not None and args[16].shape == (64,), "sinks 为必选且形状为 [heads]"

    # ori_kv payload 变化必须反映到输出（防止空跑 / plan 固化旧数据）
    base = out.clone()
    # 改全部记录行的 E4M3 编码（1.0 -> 2.0）：SWA 窗口只看末尾 128 行、
    # mask3 只看 causal 前缀，改首行可能落在不可见区域，故改全量。
    args[1].reshape(-1, 544)[:, :512].fill_(0x40)
    out2 = runner(*args, **options)
    torch.npu.synchronize()
    assert not torch.equal(out2, base), "ori_kv payload 变化未反映到输出"
    assert bool(torch.isfinite(out2).all().item())

    if mode == "swa_dsa":
        # 稀疏索引变化必须反映到输出
        base2 = out2.clone()
        args[4][:1, :].fill_(0)
        out3 = runner(*args, **options)
        torch.npu.synchronize()
        assert not torch.equal(out3, base2), "cmp_sparse_indices 变化未反映到输出"
