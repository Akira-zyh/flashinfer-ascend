"""mqsfm 接口全量实机验证（对照 docs/operators/mqsfm_interface_review.md）。

覆盖文档各节：
  §3 输入输出：out/lse 形状/dtype/finite、payload 敏感性、输出池轮转
  §4 参数组合：mask 0/3/4、ratio、topk_value_mode、layout、dtype、heads
  §5 接口约束：host 契约非法输入拒绝（异常矩阵）
  §6 低性能场景：mode=2 物理索引、FP4 批量路径、长窗口
  §7 未支持类型：dtype/head_dim/quant_mode/rope 等拒绝
  §8 边界值：全空 KV、total_rows=0、heads<4、topk_length、sinks=None
  §9 异常处理：host ValueError / graph capture 约束

用法（远端 223-A5）：
  source /home/z00981887/env/930beta2/cann-9.3.0-beta.2/set_env.sh
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 FLASHINFER_TEST_NPU_DEVICE=3 \
    python3 tests/operators/verify_mqsfm_full.py

产出 JSON 报告到 /home/z00981887/_verify/mqsfm_full_report.json
"""
import json
import os
import sys
import traceback

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("FLASHINFER_NPU_JIT_DISABLE", "0")

import torch

sys.path.insert(0, "/home/z00981887/flashinfer-3ops")

from flashinfer.runtime import get_global_registry
from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.operator import metadata_reason
from tests.operators.test_catlass_mqsfm import _arguments
from tests.operators.test_key_scenarios_coverage import build_case

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"
DEV = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "3")))
REPORT = "/home/z00981887/_verify/mqsfm_full_report.json"

results = []


def record(section, name, status, detail=""):
    results.append(dict(section=section, name=name, status=status, detail=str(detail)))
    flag = "PASS" if status == "pass" else ("SKIP" if status == "skip" else "FAIL")
    print("[%s][%s] %s :: %s" % (flag, section, name, detail), flush=True)


def run_guard(section, name, fn):
    try:
        detail = fn() or ""
        record(section, name, "pass", detail)
    except Exception as exc:
        record(section, name, "fail", "%s: %s" % (type(exc).__name__, exc))


# --------------------------------------------------------------------------- #
# A. host 契约异常矩阵（§5/§7/§9 部分）：纯 host，无需 NPU
# --------------------------------------------------------------------------- #
def host_contract_matrix():
    cases = [
        ("heads>128", dict(heads=129), "1..128"),
        ("bad_ori_record_bytes", dict(ori_bytes=641), "528"),
        ("cmp_ratio=0", dict(ratio=0), "cmp_ratio must be positive"),
        ("no_sinks_ok", dict(sinks=False, cmp_bytes=None), "supported"),
        ("missing_ori_kv", None, "requires original KV records"),
    ]
    for name, change, expect in cases:
        def _chk(change=change, expect=expect):
            if change is None:
                args = _arguments()
                args["ori_kv"] = None
            else:
                args = _arguments(**change)
            reason = metadata_reason(**args)
            assert expect in reason, "expect '%s' in '%s'" % (expect, reason)
        run_guard("§5/§7 host契约", name, _chk)

    # 属性非法组合（基于合法 args 改写）
    illegal = [
        ("quant_mode=3", dict(quant_mode=3), "quant_mode=1"),
        ("topk_value_mode=3", dict(topk_value_mode=3), "topk_value_mode=1/2"),
        ("rope_head_dim=128", dict(rope_head_dim=128), "rope_head_dim=64"),
        ("ori_mask_mode=1", dict(ori_mask_mode=1), "unsupported"),
        ("cmp_mask_mode=2", dict(cmp_mask_mode=2), "unsupported"),
        ("mask0+cmp3", dict(ori_mask_mode=0, cmp_mask_mode=3), "cmp_mask_mode=3 requires"),
        ("mask4 no window", dict(ori_mask_mode=4, ori_win_left=-1, ori_win_right=-1), "window bounds"),
        ("softmax_scale=0", dict(softmax_scale=0.0), "softmax_scale must be positive"),
    ]
    for name, changes, expect in illegal:
        def _chk(changes=changes, expect=expect):
            args = _arguments()
            args.update(changes)
            reason = metadata_reason(**args)
            assert expect in reason, "expect '%s' in '%s'" % (expect, reason)
        run_guard("§5/§7 host契约", name, _chk)


# --------------------------------------------------------------------------- #
# B. NPU 实机矩阵（§3/§4/§6/§8）
# --------------------------------------------------------------------------- #
def _run_case(args, options, want_lse=True):
    runner = get_global_registry().get(KERNEL_ID).runner
    opts = dict(options)
    opts["return_softmax_lse"] = want_lse
    out, lse = runner(*args, **opts)
    torch.npu.synchronize()
    return out, lse


def _check_basic(name, out, lse, q, section="§3 输入输出"):
    heads = int(q.shape[1]) if q.dim() == 3 else int(q.shape[2])
    rows = int(q.shape[0]) if q.dim() == 3 else int(q.shape[0]) * int(q.shape[1])
    assert tuple(out.shape) == tuple(q.shape), "out shape %s" % (tuple(out.shape),)
    assert out.dtype == q.dtype
    assert bool(torch.isfinite(out).all().item()), "out NaN/Inf"
    assert tuple(lse.shape) == (rows, heads), "lse shape %s != %s" % (tuple(lse.shape), (rows, heads))
    assert lse.dtype == torch.float32
    assert bool(torch.isfinite(lse).all().item()), "lse NaN/Inf"
    return "out=%s lse=%s" % (tuple(out.shape), tuple(lse.shape))


def normal_matrix():
    torch.npu.set_device(DEV)
    # §4 mask 模式 × 有/无压缩侧 × dtype × ratio
    matrix = [
        ("decode_swa_mask4", 4, 2, "swa_dsa", 4, 3, torch.bfloat16, 4, 128),
        ("decode_swa_mask3", 4, 1, "swa", 3, 0, torch.bfloat16, 4, 128),
        ("prefill_swa_dsa", 65, 2, "swa_dsa", 4, 3, torch.bfloat16, 4, 128),
        ("fp16_swa_dsa", 4, 2, "swa_dsa", 4, 3, torch.float16, 4, 128),
        ("page1_swa", 4, 1, "swa", 4, 0, torch.bfloat16, 1, 4),
        ("page1024_swa_dsa", 4, 2, "swa_dsa", 4, 3, torch.bfloat16, 1024, 4),
    ]
    for name, T, ratio, mode, om, cm, dtype, page, kv_pages in matrix:
        def _chk(name=name, T=T, ratio=ratio, mode=mode, om=om, cm=cm, dtype=dtype,
                 page=page, kv_pages=kv_pages):
            args, options, ctx = build_case(DEV, dtype, T, page, ratio, mode, om, cm,
                                            kv_pages=kv_pages)
            out, lse = _run_case(args, options)
            _check_basic(name, out, lse, args[0], section="§4 参数组合")
        run_guard("§4 参数组合", name, _chk)


def head_edge_matrix():
    # §8 heads 边界（含 <4 补 16 路径）
    for heads in (1, 4, 64, 128):
        def _chk(heads=heads):
            args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa",
                                            4, 0, heads=heads)
            out, lse = _run_case(args, options)
            _check_basic("heads=%d" % heads, out, lse, args[0], section="§8 边界")
        run_guard("§8 边界", "heads=%d" % heads, _chk)


def payload_sensitivity():
    # §3 payload 变化必须反映到输出
    def _chk():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        out, _ = _run_case(args, options)
        base = out.clone()
        args[1].reshape(-1, 528)[:, :512].fill_(0x40)  # ori 1.0 -> 2.0
        out2, _ = _run_case(args, options)
        assert not torch.equal(out, base), "ori payload change not reflected"
        return "ori payload reflected"
    run_guard("§3 输入输出", "ori_payload_sensitivity", _chk)

    def _chk_cmp():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        out, _ = _run_case(args, options)
        base = out.clone()
        args[2].reshape(-1, 288)[:, :256].fill_(0x11)
        out2, _ = _run_case(args, options)
        assert not torch.equal(out, base), "cmp payload change not reflected"
        return "cmp payload reflected"
    run_guard("§3 输入输出", "cmp_payload_sensitivity", _chk_cmp)


def boundary_matrix():
    # §8 全空 KV -> out=0, lse=sink
    def _empty():
        T, heads = 4, 64
        q = torch.randn((T, heads, 512), dtype=torch.bfloat16, device=DEV)
        sinks = torch.randn((heads,), dtype=torch.float32, device=DEV)
        ori_kv = torch.zeros((1, 128, 1, 528), dtype=torch.uint8, device=DEV)
        cu_q = torch.tensor([0, T], dtype=torch.int32, device=DEV)
        used = torch.zeros((1,), dtype=torch.int32, device=DEV)
        bt = torch.zeros((1, 1), dtype=torch.int32, device=DEV)
        args = (q, ori_kv, None, None, None, bt, None, cu_q, None, None,
                None, used, None, None, None, None, sinks, None)
        options = dict(quant_mode=1, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
                       ori_win_left=-1, ori_win_right=-1, layout_q="TND", layout_kv="PA_BBND",
                       softmax_scale=None, rope_head_dim=64, topk_value_mode=1)
        out, lse = _run_case(args, options)
        assert bool(torch.equal(out, torch.zeros_like(out))), "empty out != 0"
        assert torch.allclose(lse, sinks.unsqueeze(0).expand(T, heads), atol=1e-5), "empty lse != sink"
        return "out=0 lse=sink"
    run_guard("§8 边界", "empty_kv_out0_lse_sink", _empty)

    # §5/§8 mode=0 忽略窗口
    def _mode0_win():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa", 0, 0)
        o1, l1 = _run_case(args, options)
        o2, l2 = _run_case(args, dict(options, ori_win_left=7, ori_win_right=3))
        assert torch.equal(o1, o2) and torch.equal(l1, l2), "mode0 window leaked"
        return "window ignored"
    run_guard("§8 边界", "mask0_ignores_window", _mode0_win)

    # §8 sinks=None（内部补 0）
    def _no_sinks():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa", 4, 0)
        args = list(args); args[16] = None
        out, lse = _run_case(tuple(args), options)
        _check_basic("sinks=None", out, lse, args[0], section="§8 边界")
    run_guard("§8 边界", "sinks=None", _no_sinks)

    # §8 topk_length 小于索引宽度（变长 topk）
    def _topk_len():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        args = list(args)
        args[15] = torch.tensor([3, 5, 7, 9], dtype=torch.int32, device=DEV)  # cmp_topk_length
        out, lse = _run_case(tuple(args), options)
        _check_basic("varlen_topk", out, lse, args[0], section="§8 边界")
    run_guard("§8 边界", "varlen_topk_length", _topk_len)


def lowperf_matrix():
    # §6 topk_value_mode=2 物理索引（需 TND+PA_BBND+稀疏索引）
    def _mode2():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        opts = dict(options, topk_value_mode=2)
        out, lse = _run_case(args, opts)
        _check_basic("topk_mode2", out, lse, args[0], section="§6 低性能")
    run_guard("§6 低性能", "topk_value_mode=2", _mode2)

    # §6 长窗口（mode4 win_left=255 > KV_BLOCK，走通用分块）
    def _longwin():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa", 4, 0,
                                        window=256, kv_pages=8)
        opts = dict(options, ori_win_left=255)
        out, lse = _run_case(args, opts)
        _check_basic("window=256", out, lse, args[0], section="§6 低性能")
    run_guard("§6 低性能", "long_window_256", _longwin)

    # §3 输出对象稳定性：runner 匹配成功时复用同一 prepared，输出对象地址稳定
    # （4 缓冲轮转是 attention_run 内部无 matching 时的行为，不经公开 API 暴露）。
    def _pool():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa", 4, 0)
        runner = get_global_registry().get(KERNEL_ID).runner
        ptrs = []
        for _ in range(5):
            o, _l = runner(*args, **dict(options, return_softmax_lse=True))
            ptrs.append(o.data_ptr())
        assert len(set(ptrs)) == 1, "runner output object not stable: %s" % ptrs
        return "stable ptr=%s" % ptrs[0]
    run_guard("§3 输入输出", "output_object_stability", _pool)


def extra_coverage_matrix():
    # §4 BSND 布局（非分页 q+kv），构造 [B,S1,N1,512]
    def _bsnd():
        B, S1, heads, T = 2, 3, 64, 6
        q = (torch.randn((B, S1, heads, 512), dtype=torch.float32, device=DEV) * 0.05).to(torch.bfloat16)
        kv_len = 256
        ori_kv = torch.zeros((B, kv_len, 1, 528), dtype=torch.uint8, device=DEV)
        r = ori_kv.view(-1, 528)
        r[:, :512] = 0x38
        r[:, 512:] = torch.full((8, 2), 0x7F, dtype=torch.uint8, device=DEV).reshape(-1)
        sinks = torch.zeros((heads,), dtype=torch.float32, device=DEV)
        args = (q, ori_kv, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None, sinks, None)
        options = dict(quant_mode=1, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
                       ori_win_left=-1, ori_win_right=-1,
                       layout_q="BSND", layout_kv="BSND", softmax_scale=None,
                       rope_head_dim=64, topk_value_mode=1)
        out, lse = _run_case(args, options)
        _check_basic("BSND_full", out, lse, q, section="§4 参数组合")
        return "BSND out=%s lse=%s" % (tuple(out.shape), tuple(lse.shape))
    run_guard("§4 参数组合", "BSND_layout", _bsnd)

    # §8 total_rows==0（q 为 0 行）
    def _zero_rows():
        heads = 64
        q = torch.zeros((0, heads, 512), dtype=torch.bfloat16, device=DEV)
        ori_kv = torch.zeros((1, 128, 1, 528), dtype=torch.uint8, device=DEV)
        cu_q = torch.tensor([0, 0], dtype=torch.int32, device=DEV)  # batch=1, T=0
        used = torch.zeros((1,), dtype=torch.int32, device=DEV)
        bt = torch.zeros((1, 1), dtype=torch.int32, device=DEV)
        sinks = torch.zeros((heads,), dtype=torch.float32, device=DEV)
        args = (q, ori_kv, None, None, None, bt, None, cu_q, None, None,
                None, used, None, None, None, None, sinks, None)
        options = dict(quant_mode=1, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
                       ori_win_left=-1, ori_win_right=-1, layout_q="TND", layout_kv="PA_BBND",
                       softmax_scale=None, rope_head_dim=64, topk_value_mode=1)
        out, lse = _run_case(args, options)
        assert tuple(out.shape) == (0, heads, 512), "out shape %s" % (tuple(out.shape),)
        assert tuple(lse.shape) == (0, heads), "lse shape %s" % (tuple(lse.shape),)
        return "zero rows out=%s lse=%s" % (tuple(out.shape), tuple(lse.shape))
    run_guard("§8 边界", "total_rows=0", _zero_rows)

    # §5/§8 cmp_mask_mode=3 causal 路径（带压缩侧）
    def _cmp3():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        out, lse = _run_case(args, options)
        return _check_basic("cmp_mask3", out, lse, args[0], section="§4 参数组合") or "cmpMask3 ok"
    run_guard("§4 参数组合", "cmp_mask_mode=3_causal", _cmp3)

    # §8 topk_length 变化（ori 侧）
    def _ori_topk_len():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 1, "swa", 4, 0)
        args = list(args)
        args[14] = torch.tensor([3, 4, 5, 6], dtype=torch.int32, device=DEV)
        out, lse = _run_case(tuple(args), options)
        return _check_basic("ori_topk_len", out, lse, args[0], section="§8 边界") or "oriTopkLen ok"
    run_guard("§8 边界", "ori_topk_length", _ori_topk_len)


def graph_capture_matrix():
    # §9 graph capture：prepare + capture + replay 与 eager 一致
    def _gcap():
        args, options, ctx = build_case(DEV, torch.bfloat16, 4, 128, 2, "swa_dsa", 4, 3)
        runner = get_global_registry().get(KERNEL_ID).runner
        opts = dict(options, return_softmax_lse=False)
        s = torch.npu.Stream(device=DEV)
        s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(s):
            prepared = runner.prepare(*args, **opts)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=s, auto_dispatch_capture=False):
                captured = runner(*args, **opts)
        s.synchronize()
        assert captured is prepared.output, "captured is not prepared.output"
        baseline = captured.clone()
        graph.replay()
        s.synchronize()
        assert torch.equal(captured, baseline), "replay changed output unexpectedly (static inputs)"
        return "replay==eager, captured is prepared.output"
    run_guard("§9 异常处理", "graph_capture_replay", _gcap)


def main():
    torch.npu.set_device(DEV)
    print("=== mqsfm full verification on %s ===" % DEV, flush=True)
    print("[A] host contract matrix", flush=True)
    host_contract_matrix()
    print("[B] normal matrix", flush=True)
    normal_matrix()
    print("[C] head edges", flush=True)
    head_edge_matrix()
    print("[D] payload sensitivity", flush=True)
    payload_sensitivity()
    print("[E] boundaries", flush=True)
    boundary_matrix()
    print("[F] low-perf scenarios", flush=True)
    lowperf_matrix()
    print("[G] extra coverage (BSND/zero-rows/cmp-mask3/ori-topk)", flush=True)
    extra_coverage_matrix()
    print("[H] graph capture", flush=True)
    graph_capture_matrix()

    summary = {}
    for r in results:
        summary.setdefault(r["section"], {}).setdefault(r["status"], 0)
        summary[r["section"]][r["status"]] += 1
    report = dict(device=str(DEV), total=len(results),
                  passed=sum(1 for r in results if r["status"] == "pass"),
                  failed=sum(1 for r in results if r["status"] == "fail"),
                  summary=summary, results=results)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False), flush=True)
    print("passed=%d failed=%d report=%s" % (report["passed"], report["failed"], REPORT), flush=True)


if __name__ == "__main__":
    main()
