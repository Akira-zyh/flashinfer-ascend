"""mqsfm 泛化精度矩阵：覆盖当前全部受支持形态并断言融合快路。

与 test_mqsfm_precision_matrix.py 的 56 例互补，本文件把以下维度交叉展开：
  * SWA / CSA（含内部 topk_value_mode=2 物理索引）
  * bf16 / fp16 原生路径
  * TND / BSND query，PA_BBND / TND / BSND KV
  * batch=1/2、均匀与非均匀 query 分段、heads=1/4/64/128
  * page=1/16/128/1024、cmp_ratio=1/2、topk=512/1024、变长 topk
  * ori_mask_mode=0/3/4、cmp_mask_mode=0/3、窗口 1/128/256/512
  * 显式 softmax_scale 与非零 sinks

每例都做两件事：
  1. 在调用 run_records 期间拦截 tla.compile / _compact_records /
     _decode_indexed，断言只命中 SWA/CSA 融合 kernel，且绝不发生稠密反量化；
  2. 与独立的「torch 解码记录 + K.run 稠密主计算」参考逐元素比对输出和 lse，
     并用一个数据变体确认输出确实随 payload 改变（防止固化 plan 空跑）。

结果写入 tests/operators/results/precision_generalized.jsonl。
"""
import json
import math
import os

import pytest
import torch

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K

_ATOL, _RTOL = 5e-3, 5e-3
_LSE_ATOL, _LSE_RTOL = 5e-2, 5e-2
_RESULTS = os.path.join(
    os.path.dirname(__file__), "results", "precision_generalized.jsonl")


def _case(name, dtype, *, mode="swa", batch=1, sq=4, spans=None, page=128,
          kv_pages=4, cmp_ratio=1, ori_mask=4, cmp_mask=0, heads=64,
          window=128, topk=512, layout_q="TND", layout_kv="PA_BBND",
          topk_mode=1, scale=None, sinks_nonzero=False, topk_var=False):
    total_rows = sum(spans) if spans else batch * sq
    return dict(
        name=name, dtype=dtype, mode=mode, batch=batch, sq=sq, spans=spans,
        page=page, kv_pages=kv_pages, cmp_ratio=cmp_ratio, ori_mask=ori_mask,
        cmp_mask=cmp_mask, heads=heads, window=window, topk=topk,
        layout_q=layout_q, layout_kv=layout_kv, topk_mode=topk_mode,
        scale=scale, sinks_nonzero=sinks_nonzero, topk_var=topk_var,
        total_rows=total_rows,
    )


CASES = (
    # SWA：多 batch / 非均匀分段 / 非分页 KV / heads 边界 / 窗口边界
    _case("swa_bf16_mb_uneven", torch.bfloat16, batch=2, spans=(3, 5),
          sinks_nonzero=True),
    _case("swa_fp16_mb_uneven", torch.float16, batch=2, spans=(3, 5)),
    _case("swa_bf16_bsnd_full", torch.bfloat16, batch=2, sq=3, ori_mask=0,
          layout_q="BSND", layout_kv="BSND"),
    _case("swa_fp16_bsnd_causal", torch.float16, batch=2, sq=4, ori_mask=3,
          layout_q="BSND", layout_kv="BSND", scale=0.03),
    _case("swa_bf16_tnd_kv_win64", torch.bfloat16, batch=2, spans=(2, 4),
          window=64, layout_kv="TND"),
    _case("swa_bf16_heads1_causal", torch.bfloat16, heads=1, page=16,
          ori_mask=3),
    _case("swa_bf16_heads128_win256", torch.bfloat16, heads=128, page=1024,
          window=256, kv_pages=4),
    _case("swa_fp16_heads4_page1", torch.float16, heads=4, page=1, sq=1),
    _case("swa_bf16_win1", torch.bfloat16, window=1, sinks_nonzero=True),
    _case("swa_fp16_tnd_kv_full", torch.float16, batch=2, spans=(4, 4),
          ori_mask=0, layout_kv="TND"),
    # CSA：多 batch / 非分页 KV / heads 边界 / 物理索引 / 变长 topk / 大窗口
    _case("csa_bf16_mb_uneven", torch.bfloat16, mode="csa", batch=2,
          spans=(3, 5), cmp_ratio=2, ori_mask=4, cmp_mask=3),
    _case("csa_fp16_mb_uneven", torch.float16, mode="csa", batch=2,
          spans=(3, 5), cmp_ratio=2, ori_mask=4, cmp_mask=3),
    _case("csa_bf16_bsnd_causal", torch.bfloat16, mode="csa", batch=2, sq=3,
          cmp_ratio=2, ori_mask=3, cmp_mask=0, layout_q="BSND",
          layout_kv="BSND"),
    _case("csa_fp16_bsnd_full", torch.float16, mode="csa", batch=2, sq=4,
          cmp_ratio=1, ori_mask=0, cmp_mask=0, layout_q="BSND",
          layout_kv="BSND", scale=0.04),
    _case("csa_bf16_tnd_kv", torch.bfloat16, mode="csa", batch=2,
          spans=(2, 4), cmp_ratio=2, ori_mask=4, cmp_mask=3, layout_kv="TND"),
    _case("csa_bf16_heads1", torch.bfloat16, mode="csa", heads=1,
          cmp_ratio=2, ori_mask=4, cmp_mask=3),
    _case("csa_bf16_heads128_page16", torch.bfloat16, mode="csa", heads=128,
          page=16, cmp_ratio=2, ori_mask=3, cmp_mask=3),
    _case("csa_fp16_page1_cmp0", torch.float16, mode="csa", page=1,
          cmp_ratio=2, ori_mask=4, cmp_mask=0),
    _case("csa_bf16_topk1024_p1024", torch.bfloat16, mode="csa", page=1024,
          cmp_ratio=2, ori_mask=4, cmp_mask=3, topk=1024),
    _case("csa_bf16_varlen_topk", torch.bfloat16, mode="csa", cmp_ratio=2,
          ori_mask=4, cmp_mask=3, topk_var=True),
    _case("csa_bf16_phys_idx", torch.bfloat16, mode="csa", cmp_ratio=2,
          ori_mask=4, cmp_mask=3, topk_mode=2),
    _case("csa_fp16_phys_idx", torch.float16, mode="csa", cmp_ratio=2,
          ori_mask=4, cmp_mask=3, topk_mode=2),
    _case("csa_fp16_win512", torch.float16, mode="csa", cmp_ratio=2,
          ori_mask=4, cmp_mask=3, window=512),
    _case("csa_bf16_explicit_scale", torch.bfloat16, mode="csa", cmp_ratio=1,
          ori_mask=4, cmp_mask=0, scale=0.02, sinks_nonzero=True),
    _case("csa_fp16_explicit_scale", torch.float16, mode="csa", cmp_ratio=2,
          ori_mask=4, cmp_mask=3, scale=0.02, sinks_nonzero=True),
)

_IDS = [
    "%s-%s-v%d" % (c["name"], "fp16" if c["dtype"] == torch.float16 else "bf16", v)
    for c in CASES for v in (0, 1)
]


def _clear_all():
    for name in (
        "_EXECUTOR_CACHE", "_LAUNCH_PLAN", "_CU_CACHE", "_INT_LIST_CACHE",
        "_LIST_CACHE", "_PAGE_CACHE", "_REMAP_CACHE", "_OUT_POOL", "_LSE_POOL",
        "_SCRATCH", "_SMALL_HEAD_SCRATCH", "_SMALL_HEAD_INDEX", "_TOPK_FULL",
        "_SWA_CMP_ZERO",
    ):
        cache = getattr(K, name, None)
        if cache is not None and hasattr(cache, "clear"):
            cache.clear()


def _fill_ori(records, device):
    flat = records.reshape(-1, 528)
    codes = torch.tensor((0x30, 0x38, 0x3C, 0x40), dtype=torch.uint8, device=device)
    pick = (torch.arange(flat.shape[0], device=device) * 13 + 5) % 4
    flat[:, :512] = codes[pick][:, None]
    flat[:, 512:].fill_(0x7F)


def _fill_cmp(records, device):
    flat = records.reshape(-1, 288)
    codes = torch.tensor((0x00, 0x11, 0x22, 0x33), dtype=torch.uint8, device=device)
    pick = (torch.arange(flat.shape[0], device=device) * 11 + 2) % 4
    flat[:, :256] = codes[pick][:, None]
    flat[:, 256:].fill_(0x38)


def _build_case(case, device):
    batch, heads = case["batch"], case["heads"]
    page, ratio = case["page"], case["cmp_ratio"]
    win = case["window"]
    kv_len = max(win * 2, page * case["kv_pages"])
    kv_len = ((kv_len + page - 1) // page) * page
    cmp_len = max(1, kv_len // ratio)
    cmp_len = ((cmp_len + page - 1) // page) * page
    total_rows = case["total_rows"]

    x = torch.arange(total_rows * heads * 512, device=device, dtype=torch.float32)
    q = (torch.sin(x * 0.37 + 0.13) * 0.05).reshape(-1, heads, 512).to(case["dtype"])
    if case["layout_q"] == "BSND":
        q = q.reshape(batch, case["sq"], heads, 512)

    layout_kv = case["layout_kv"]
    if layout_kv == "PA_BBND":
        n_ori_pages, n_cmp_pages = kv_len // page, cmp_len // page
        ori_kv = torch.empty(
            (batch * n_ori_pages, page, 1, 528), dtype=torch.uint8, device=device)
        _fill_ori(ori_kv, device)
        ori_bt = torch.stack([
            b * n_ori_pages + (torch.arange(n_ori_pages, device=device) + 1) % n_ori_pages
            for b in range(batch)
        ]).to(torch.int32)
        used_ori = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
        if case["mode"] == "csa":
            cmp_kv = torch.empty(
                (batch * n_cmp_pages, page, 1, 288), dtype=torch.uint8, device=device)
            _fill_cmp(cmp_kv, device)
            cmp_bt = torch.stack([
                b * n_cmp_pages + (torch.arange(n_cmp_pages, device=device) + 1) % n_cmp_pages
                for b in range(batch)
            ]).to(torch.int32)
            used_cmp = torch.full((batch,), cmp_len, dtype=torch.int32, device=device)
            cmp_phys_rows = batch * n_cmp_pages * page
        else:
            cmp_kv = cmp_bt = used_cmp = None
            cmp_phys_rows = 0
        cu_ori = cu_cmp = None
    elif layout_kv == "BSND":
        ori_kv = torch.empty((batch, kv_len, 1, 528), dtype=torch.uint8, device=device)
        _fill_ori(ori_kv, device)
        ori_bt = used_ori = cu_ori = None
        if case["mode"] == "csa":
            cmp_kv = torch.empty((batch, cmp_len, 1, 288), dtype=torch.uint8, device=device)
            _fill_cmp(cmp_kv, device)
            cmp_bt = used_cmp = cu_cmp = None
        else:
            cmp_kv = cmp_bt = used_cmp = cu_cmp = None
        cmp_phys_rows = cmp_len
    else:  # TND KV
        ori_kv = torch.empty((batch * kv_len, 1, 528), dtype=torch.uint8, device=device)
        _fill_ori(ori_kv, device)
        ori_bt = cu_ori = None
        used_ori = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
        if case["mode"] == "csa":
            cmp_kv = torch.empty((batch * cmp_len, 1, 288), dtype=torch.uint8, device=device)
            _fill_cmp(cmp_kv, device)
            cmp_bt = cu_cmp = None
            used_cmp = torch.full((batch,), cmp_len, dtype=torch.int32, device=device)
        else:
            cmp_kv = cmp_bt = used_cmp = cu_cmp = None
        cmp_phys_rows = cmp_len

    if case["layout_q"] == "TND":
        spans = case["spans"] or (total_rows // batch,) * batch
        cu_q = torch.tensor((0,) + tuple(
            sum(spans[:i + 1]) for i in range(batch)), dtype=torch.int32, device=device)
        used_q = None
    else:
        cu_q = used_q = None

    cmp_idx = cmp_topk = None
    if case["mode"] == "csa":
        torch.manual_seed(0)
        limit = cmp_phys_rows if case["topk_mode"] == 2 else cmp_len
        start = 0 if case["topk_mode"] == 2 else 0
        cmp_idx = (
            torch.randint(start, limit, (total_rows, case["topk"]),
                          dtype=torch.int32, device=device)
        )
        if case["topk_var"]:
            cmp_topk = torch.tensor(
                [3 + (i % 4) * 2 for i in range(total_rows)],
                dtype=torch.int32, device=device)

    if case["sinks_nonzero"]:
        sinks = torch.sin(
            torch.arange(heads, device=device, dtype=torch.float32) * 0.7) * 0.01
    else:
        sinks = torch.zeros((heads,), dtype=torch.float32, device=device)

    args = (
        q, ori_kv, cmp_kv, None, cmp_idx, ori_bt, cmp_bt, cu_q, cu_ori, cu_cmp,
        used_q, used_ori, used_cmp, None, None, cmp_topk, sinks, None,
    )
    om = case["ori_mask"]
    options = dict(
        quant_mode=1, cmp_ratio=ratio, ori_mask_mode=om, cmp_mask_mode=case["cmp_mask"],
        ori_win_left=(win - 1 if om == 4 else -1),
        ori_win_right=(0 if om == 4 else -1),
        layout_q=case["layout_q"], layout_kv=layout_kv,
        softmax_scale=case["scale"], rope_head_dim=64,
        topk_value_mode=case["topk_mode"],
    )
    ctx = dict(cmp_len=cmp_len, cmp_phys_rows=cmp_phys_rows, kv_len=kv_len,
               page=page, topk=case["topk"])
    return args, options, ctx


def _entry_kwargs(args, options):
    kw = dict(options)
    kw.pop("quant_mode", None)
    kw.update(
        ori_kv=args[1], cmp_kv=args[2], cmp_sparse_indices=args[4],
        ori_block_table=args[5], cmp_block_table=args[6],
        cu_seqlens_q=args[7], cu_seqlens_ori_kv=args[8], cu_seqlens_cmp_kv=args[9],
        seqused_q=args[10], seqused_ori_kv=args[11], seqused_cmp_kv=args[12],
        cmp_residual_kv=args[13], ori_topk_length=args[14], cmp_topk_length=args[15],
        sinks=args[16],
    )
    return kw


def _perturb(args, options, ctx, device):
    x = torch.arange(args[0].numel(), device=device, dtype=torch.float32)
    args[0].copy_((torch.cos(x * 0.29 + 0.7) * 0.06)
                  .reshape(args[0].shape).to(args[0].dtype))
    _fill_ori(args[1], device)
    args[1].reshape(-1, 528)[:, :512].fill_(0x40)
    if args[2] is not None:
        _fill_cmp(args[2], device)
        args[2].reshape(-1, 288)[:, :256].fill_(0x22)
        limit = ctx["cmp_phys_rows"] if options["topk_value_mode"] == 2 else ctx["cmp_len"]
        args[4].copy_(torch.randint(0, limit, args[4].shape,
                                    dtype=torch.int32, device=device))
    args[16].copy_(torch.cos(
        torch.arange(args[16].numel(), device=device, dtype=torch.float32) * 0.53) * 0.02)
    options["softmax_scale"] = 512 ** -0.5


def _signature(out, lse):
    f = out.float()
    return (round(f.mean().item(), 6), round(f.std().item(), 6),
            [round(v, 6) for v in f.reshape(-1)[:8].tolist()],
            round(lse.float().mean().item(), 6))


def _records_out_traced(args, options, case):
    """调用 run_records 并断言只走 SWA/CSA 融合 kernel，无稠密反量化。"""
    events = []
    orig_compile = K.tla.compile
    orig_compact = K._compact_records
    orig_decode_indexed = K._decode_indexed

    def traced_compile(fn, *compile_args, **compile_kwargs):
        events.append(getattr(fn, "__name__", repr(fn)))
        return orig_compile(fn, *compile_args, **compile_kwargs)

    def no_dense(*dense_args, **dense_kwargs):
        raise AssertionError("supported case fell back to dense dequant")

    K.tla.compile = traced_compile
    K._compact_records = no_dense
    K._decode_indexed = no_dense
    try:
        ret = K.run_records(args[0], 1, **_entry_kwargs(args, options),
                            return_softmax_lse=True)
    finally:
        K.tla.compile = orig_compile
        K._compact_records = orig_compact
        K._decode_indexed = orig_decode_indexed

    allowed = (
        ("sparse_flash_mla_swa_fused_kernel",)
        if case["mode"] == "swa"
        else ("sparse_flash_mla_csa_batched_kernel", "sparse_flash_mla_csa_kernel")
    )
    assert any(name in events for name in allowed), (
        "%s: expected %s in compiled kernels, got %s"
        % (case["name"], allowed, events))
    assert not any("dequant" in name for name in events), events
    torch.npu.synchronize()
    return ret[0], ret[1], events


def _dense_out(args, options, dtype):
    """独立参考：torch 解码记录 + K.run 稠密主计算。"""
    kw = _entry_kwargs(args, options)
    kw["ori_kv"] = K.decode_ori_records_torch(args[1], dtype=dtype)
    if args[2] is not None:
        cmp_dense = K.decode_cmp_records_torch(args[2])
        kw["cmp_kv"] = cmp_dense.to(dtype) if dtype != torch.bfloat16 else cmp_dense
    ret = K.run(args[0], 1, **kw, return_softmax_lse=True)
    torch.npu.synchronize()
    return ret[0], ret[1]


_BASE_SIG = {}


def _record_result(case, variant, tier, diff, rel, cos, lse_diff, sig, events):
    os.makedirs(os.path.dirname(_RESULTS), exist_ok=True)
    with open(_RESULTS, "a") as f:
        f.write(json.dumps(dict(
            case="%s-v%d" % (case["name"], variant),
            mode=case["mode"], dtype=str(case["dtype"]).replace("torch.", ""),
            layout="%s/%s" % (case["layout_q"], case["layout_kv"]),
            tier=tier, max_abs_diff=diff, rel=rel, cos=cos,
            max_lse_diff=lse_diff, signature=sig, kernels=events,
        )) + "\n")


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "case,variant", [(c, v) for c in CASES for v in (0, 1)], ids=_IDS)
def test_generalized_precision(case, variant, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "4")))
    torch.npu.set_device(device)
    _clear_all()

    args, options, ctx = _build_case(case, device)
    if variant:
        _perturb(args, options, ctx, device)
    out, lse, events = _records_out_traced(args, options, case)
    expect, expect_lse = _dense_out(args, options, case["dtype"])

    assert out.shape == args[0].shape and out.dtype == case["dtype"]
    assert lse.shape == expect_lse.shape and lse.dtype == torch.float32
    assert bool(torch.isfinite(out).all().item()), "out 含 NaN/Inf"
    assert bool(torch.isfinite(lse).all().item()), "lse 含 NaN/Inf"
    assert bool(torch.isfinite(expect).all().item()), "参考 out 含 NaN/Inf"

    diff = (out.float() - expect.float()).abs().max().item()
    a, b = out.float().flatten(), expect.float().flatten()
    cos = torch.nn.functional.cosine_similarity(a[None], b[None]).item()
    rel = diff / (b.abs().max().item() + 1e-6)
    strict = torch.allclose(out, expect, atol=_ATOL, rtol=_RTOL)
    if strict:
        tier = "strict"
    else:
        tier = "schedule"
        assert diff < 0.12 and rel < 0.15 and cos > 0.995, (
            "%s-v%d 输出不一致: max_abs_diff=%.6g rel=%.4g cos=%.6g"
            % (case["name"], variant, diff, rel, cos))

    lse_diff = (lse - expect_lse).abs().max().item()
    assert torch.allclose(lse, expect_lse, atol=_LSE_ATOL, rtol=_LSE_RTOL), (
        "%s-v%d lse 不一致: max_abs_diff=%.6g" % (case["name"], variant, lse_diff))

    sig = _signature(out, lse)
    if variant == 0:
        _BASE_SIG[case["name"]] = sig
    else:
        base = _BASE_SIG.get(case["name"])
        if base is not None:
            assert base != sig, "%s 两个数据变体输出相同（疑似空跑）" % case["name"]

    _record_result(case, variant, tier, diff, rel, cos, lse_diff, sig, events)
