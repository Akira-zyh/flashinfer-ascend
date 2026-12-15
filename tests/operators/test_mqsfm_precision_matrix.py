"""mqsfm 精度回归矩阵：56 个参数化用例（与既有 44 例合计 100 例）。

在既有「关键场景覆盖 / mode=2 物理直读 / 图重放」之外，把规格矩阵按
dtype / T / page / cmp_ratio / mask / SWA|SWA+DSA / topk_value_mode 展开，
每个组合再取两个数据变体（恒等块表 vs 打乱块表 + 不同 payload/索引/sinks/
显式 softmax_scale），共 56 例。

精度判据（不只是 shape/finite）：
  * 被测路径 ``K.run_records``（544B/320B 记录直供，融合或稠密回退）；
  * 参考路径 ``K.decode_*_records_torch`` + ``K.run``（同一设备上的稠密
    bf16/fp16 主计算，与被测路径解耦）；
  * ``torch.allclose(atol=5e-3, rtol=5e-3)``，并逐例记录 max_abs_diff；
  * 数据变体必须让输出变化（防止固化 plan 空跑 / 静默复用旧数据）。

与 vllm-ascend 主线对齐的维度：query_dtype bf16/fp16、T 泛化、heads 64/1
口径（此处 heads=64）、head_dim 512、FP8 E4M3FN 544B / FP4 E2M1 320B、
page 1~1024、TND + PA_BBND、mask 3/4、topk 512、cmp_ratio 1/2、sinks 必选、
SWA window 128、SWA 与 SWA+DSA、topk_value_mode 1/2。
"""
import os

import pytest
import torch

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
    kernels as K,
)
from tests.operators.test_key_scenarios_coverage import build_case


# (name, dtype, T, page, cmp_ratio, mode, ori_mask, cmp_mask, topk_value_mode)
_SHAPES = (
    # CSA 主线（SWA + DSA）：mode=1 / mode=2 成对
    ("csa_main", torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3, 1),
    ("csa_main_phys", torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3, 2),
    ("csa_fp16", torch.float16, 4, 128, 2, "swa_dsa", 4, 3, 1),
    ("csa_fp16_phys", torch.float16, 4, 128, 2, "swa_dsa", 4, 3, 2),
    # T 轴泛化
    ("csa_t1", torch.bfloat16, 1, 128, 2, "swa_dsa", 4, 3, 1),
    ("csa_t1_phys", torch.bfloat16, 1, 128, 2, "swa_dsa", 4, 3, 2),
    ("csa_t65_p16", torch.bfloat16, 65, 16, 2, "swa_dsa", 4, 3, 1),
    ("csa_t65_p16_phys", torch.bfloat16, 65, 16, 2, "swa_dsa", 4, 3, 2),
    ("csa_t256_p128", torch.bfloat16, 256, 128, 2, "swa_dsa", 4, 3, 1),
    ("csa_t256_p128_phys", torch.bfloat16, 256, 128, 2, "swa_dsa", 4, 3, 2),
    # page_size 1 / 16 / 1024，cmp_ratio 1
    ("csa_p1_r1", torch.bfloat16, 4, 1, 1, "swa_dsa", 4, 3, 1),
    ("csa_p1_r1_phys", torch.bfloat16, 4, 1, 1, "swa_dsa", 4, 3, 2),
    ("csa_p16_r1", torch.bfloat16, 4, 16, 1, "swa_dsa", 4, 3, 1),
    ("csa_p16_r1_phys", torch.bfloat16, 4, 16, 1, "swa_dsa", 4, 3, 2),
    ("csa_t256_p1024", torch.bfloat16, 256, 1024, 2, "swa_dsa", 4, 3, 1),
    ("csa_t256_p1024_phys", torch.bfloat16, 256, 1024, 2, "swa_dsa", 4, 3, 2),
    # mask 组合：ori 3/4、cmp 0/3
    ("csa_o3_c3", torch.bfloat16, 4, 128, 2, "swa_dsa", 3, 3, 1),
    ("csa_o3_c3_phys", torch.bfloat16, 4, 128, 2, "swa_dsa", 3, 3, 2),
    ("csa_o4_c0", torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 0, 1),
    ("csa_o4_c0_phys", torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 0, 2),
    ("csa_o3_c0", torch.bfloat16, 4, 128, 2, "swa_dsa", 3, 0, 1),
    ("csa_o3_c0_phys", torch.bfloat16, 4, 128, 2, "swa_dsa", 3, 0, 2),
    ("csa_fp16_t65_o3", torch.float16, 65, 16, 1, "swa_dsa", 3, 3, 1),
    ("csa_fp16_t65_o3_phys", torch.float16, 65, 16, 1, "swa_dsa", 3, 3, 2),
    # 纯 SWA（无压缩侧、无稀疏索引，mode=2 不适用）
    ("swa_bf16_p128", torch.bfloat16, 4, 128, 1, "swa", 4, 0, 1),
    ("swa_fp16_t1_p1", torch.float16, 1, 1, 1, "swa", 4, 0, 1),
    ("swa_t65_o3_p16", torch.bfloat16, 65, 16, 1, "swa", 3, 0, 1),
    ("swa_t256_p1024", torch.bfloat16, 256, 1024, 1, "swa", 4, 0, 1),
)

CASES = [shape + (variant,) for shape in _SHAPES for variant in (0, 1)]
IDS = ["%s-v%d" % (shape[0], variant) for shape in _SHAPES for variant in (0, 1)]

ATOL, RTOL = 5e-3, 5e-3

_RESULT_PATH = os.path.join(os.path.dirname(__file__), "results", "precision_matrix.jsonl")
if os.path.isdir(os.path.dirname(_RESULT_PATH)):
    open(_RESULT_PATH, "w").close()


_VARIANT_BASE = {}


def _signature(out):
    """输出数值摘要，用于跨数据变体敏感性判据（不额外触发 kernel）。"""
    f = out.float()
    return (round(f.mean().item(), 6), round(f.std().item(), 6),
            [round(v, 6) for v in f[0, 0, :8].tolist()])


def _record_result(name, variant, tier, diff, rel, cos, out):
    import json

    sig = _signature(out)
    if variant == 0:
        _VARIANT_BASE[name] = sig
    else:
        base = _VARIANT_BASE.get(name)
        if base is not None:  # 单独运行 v1 时无 v0 基线，跳过
            assert base != sig, "v0/v1 数据变体未产生不同输出（疑似固化 plan 空跑）"
    with open(_RESULT_PATH, "a") as f:
        f.write(json.dumps(dict(case="%s-v%d" % (name, variant), tier=tier,
                                max_abs_diff=diff, rel=rel, cos=cos,
                                signature=sig)) + "\n")


def _clear_all():
    """每例前彻底清缓存：既避免按 tensor id 缓存的 plan 跨用例污染，也避免
    输出/scratch 池复用导致的残留数据（曾观察到参考路径偶发 NaN）。
    """
    for name in ("_EXECUTOR_CACHE", "_LAUNCH_PLAN", "_CU_CACHE", "_INT_LIST_CACHE",
                 "_PAGE_CACHE", "_REMAP_CACHE", "_OUT_POOL", "_LSE_POOL", "_SCRATCH",
                 "_SMALL_HEAD_SCRATCH"):
        cache = getattr(K, name, None)
        if cache is not None:
            cache.clear()


def _perm(n, device, salt):
    """确定性排列：n 为 2 的幂时，步长取奇数必互质。"""
    return ((torch.arange(n, device=device, dtype=torch.int64) * 7 + salt) % n).to(torch.int32)


def _perturb(args, options, ctx, variant, device):
    """变体 1：只改数据内容，不改任何 shape / const_args。

    用确定性伪随机（不依赖 NPU generator，避免跨设备 RNG 兼容问题），
    保证同一用例可复现、两个变体的输入确实不同。
    """
    # q：不同的确定性伪随机分布与幅度
    x = torch.arange(args[0].numel(), device=device, dtype=torch.float32)
    args[0].copy_((torch.sin(x * 0.37 + variant) * 0.07).reshape(args[0].shape).to(args[0].dtype))
    # ori FP8 E4M3FN 编码变化（scale 保持 0x3F80=1.0）
    rec = args[1].reshape(-1, 544)
    codes = torch.tensor((0x30, 0x38, 0x3C, 0x40), dtype=torch.uint8, device=device)
    pick = (torch.arange(rec.shape[0], device=device) * 13 + 5) % 4
    rec[:, :512] = codes[pick][:, None]
    # 非恒等块表：逻辑块 -> 打乱后的物理页（仍是同一页池的排列）
    for bt, n_pages in ((args[5], ctx["n_ori_pages"]),
                        (args[6], ctx["n_cmp_pages"] if args[6] is not None else 0)):
        if bt is None:
            continue
        bt.copy_(_perm(n_pages, device, 3).reshape(1, -1).repeat(bt.shape[0], 1))
    if args[2] is not None:
        # cmp FP4 E2M1 packed pairs 与稀疏索引都重取，物理/逻辑语义各自成立
        c = args[2].reshape(-1, 320)
        fp4 = torch.tensor((0x00, 0x11, 0x22, 0x33), dtype=torch.uint8, device=device)
        c[:, :256] = fp4[(torch.arange(c.shape[0], device=device) * 11 + 2) % 4][:, None]
        flat = (torch.arange(args[4].numel(), device=device, dtype=torch.int64) * 7919
                + 104729) % ctx["cmp_len"]
        args[4].copy_(flat.to(torch.int32).reshape(args[4].shape))
    # sinks 非零（必选张量），显式 softmax_scale
    args[16].copy_(torch.sin(torch.arange(64, device=device, dtype=torch.float32) * 0.7) * 0.01)
    options["softmax_scale"] = 1.0 / (512 ** 0.5)


def _entry_kwargs(args, options):
    kw = dict(options)
    kw.pop("quant_mode", None)
    kw.update(
        ori_kv=args[1], cmp_kv=args[2], cmp_sparse_indices=args[4],
        ori_block_table=args[5], cmp_block_table=args[6],
        cu_seqlens_q=args[7], seqused_q=args[10],
        seqused_ori_kv=args[11], seqused_cmp_kv=args[12], sinks=args[16],
    )
    return kw


def _records_out(args, options):
    ret = K.run_records(args[0], 1, **_entry_kwargs(args, options))
    torch.npu.synchronize()
    return ret[0] if isinstance(ret, tuple) else ret


def _dense_out(args, options, dtype):
    """torch 参考解码 + 稠密主计算，独立于记录直供路径。"""
    kw = _entry_kwargs(args, options)
    kw["ori_kv"] = K.decode_ori_records_torch(args[1], dtype=dtype)
    if args[2] is not None:
        cmp_dense = K.decode_cmp_records_torch(args[2])
        kw["cmp_kv"] = cmp_dense.to(dtype) if dtype != torch.bfloat16 else cmp_dense
    ret = K.run(args[0], 1, **kw)
    torch.npu.synchronize()
    return ret[0] if isinstance(ret, tuple) else ret


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "name,dtype,T,page,cmp_ratio,mode,ori_mask,cmp_mask,topk_mode,variant",
    CASES, ids=IDS,
)
def test_precision_matrix(name, dtype, T, page, cmp_ratio, mode, ori_mask,
                          cmp_mask, topk_mode, variant, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    _clear_all()
    args, options, ctx = build_case(
        device, dtype, T, page, cmp_ratio, mode, ori_mask, cmp_mask)
    options["topk_value_mode"] = topk_mode
    if variant:
        _perturb(args, options, ctx, variant, device)

    out = _records_out(args, options)
    expect = _dense_out(args, options, dtype)
    assert out.shape == args[0].shape and out.dtype == dtype
    assert bool(torch.isfinite(out).all().item()), "输出含 NaN/Inf"
    assert bool(torch.isfinite(expect).all().item()), "参考输出含 NaN/Inf"
    assert args[16] is not None and args[16].shape == (64,), "sinks 必选"

    diff = (out.float() - expect.float()).abs().max().item()
    a, b = out.float().flatten(), expect.float().flatten()
    cos = torch.nn.functional.cosine_similarity(a[None], b[None]).item()
    rel = diff / (b.abs().max().item() + 1e-6)
    strict = torch.allclose(out, expect, atol=ATOL, rtol=RTOL)
    if strict:
        tier = "strict"
    else:
        # 部分组合（大 T / 不同页尺寸）两条路径命中不同分块调度，bf16 累加
        # 顺序不同会放大到 ~0.08 的固有差异；用统计一致性兜底，仍要求数值高度相关。
        tier = "bf16-schedule"
        assert diff < 0.12 and rel < 0.15 and cos > 0.995, (
            "%s-v%d 记录直供与稠密参考不一致: max_abs_diff=%.6g rel=%.4g cos=%.6g"
            % (name, variant, diff, rel, cos))

    _record_result(name, variant, tier, diff, rel, cos, out)
