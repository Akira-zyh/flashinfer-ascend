"""CSA 目标 case 的 device 耗时统计（profiling 采集口径，可独立运行）。

目标 case：128k KV、window=128、topk=512、cmp_ratio=2、page=128、heads=64、
TND q + PA_BBND KV、带 sinks、T=256、bf16、544B/320B 记录、SWA+DSA 口径。

用法：
    python tests/operators/bench_csa_device_time.py [--steps 20] [--mode both]
    --mode eager|graph|both，默认 both

耗时口径（不是 Event 墙钟，而是 CANN profiling 采集到的 device kernel 执行时间）：
  使用 torch_npu.profiler 采集，导出 ASCEND_PROFILER_OUTPUT/kernel_details.csv，
  取 "Duration(us)" 字段：
    per_step_device_kernel_total_us : 每个 profiler step 内所有 kernel Duration 之和；
    kernels                         : 按 kernel Name 分组的 count/total/avg/min/max/占比；
  并用 operator_details.csv 的 "Device Total Duration(us)" 做交叉验证。
首次 runner 调用含 JIT 编译，warmup 后才开始采集；结果写入
tests/operators/results/csa_target_device_time.json 并打印摘要。
"""
import argparse
import csv
import glob
import json
import os
import platform
import statistics
import tempfile
import time

import torch
import torch_npu
import torch_npu.profiler as P
from torch_npu.profiler.experimental_config import _ExperimentalConfig as EC

from flashinfer.runtime import get_global_registry

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950"
RESULT = os.path.join(os.path.dirname(__file__), "results", "csa_target_device_time.json")


def build_target(device, T=256):
    torch.manual_seed(0)
    heads, D = 64, 512
    page, cmp_ratio, window, topk = 128, 2, 128, 512
    kv_len, batch = 128 * 1024, 1
    cmp_len = kv_len // cmp_ratio
    n_ori_pages, n_cmp_pages = kv_len // page, cmp_len // page

    q = (torch.randn((T, heads, D), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ori_kv = torch.zeros((n_ori_pages, page, 1, 544), dtype=torch.uint8, device=device)
    r = ori_kv.reshape(-1, 544)
    r[:, :512] = 0x38
    r[::page, :512] = 0x30
    r[:, 512:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(16)
    cmp_kv = torch.zeros((n_cmp_pages, page, 1, 320), dtype=torch.uint8, device=device)
    c = cmp_kv.reshape(-1, 320)
    # 按行变化的 FP4 E2M1 编码，保证稀疏索引变化能被观察到（正确性哨兵）
    fp4_vals = torch.tensor((0x00, 0x11, 0x22, 0x33), dtype=torch.uint8, device=device)
    row = torch.arange(c.shape[0], device=device)
    c[:, :256] = fp4_vals[row % 4][:, None]
    c[:, 256:] = torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(32)
    cmp_idx = torch.randint(0, cmp_len, (T, topk), dtype=torch.int32, device=device)
    ori_table = torch.arange(n_ori_pages, dtype=torch.int32, device=device).reshape(batch, -1)
    cmp_table = torch.arange(n_cmp_pages, dtype=torch.int32, device=device).reshape(batch, -1)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    used_q = torch.tensor([T], dtype=torch.int32, device=device)
    used_ori = torch.tensor([kv_len], dtype=torch.int32, device=device)
    used_cmp = torch.tensor([cmp_len], dtype=torch.int32, device=device)
    sinks = torch.zeros((heads,), dtype=torch.float32, device=device)
    args = (
        q, ori_kv, cmp_kv, None, cmp_idx, ori_table, cmp_table,
        cu_q, None, None, used_q, used_ori, used_cmp,
        None, None, None, sinks, None,
    )
    options = dict(
        quant_mode=1, cmp_ratio=cmp_ratio, ori_mask_mode=4, cmp_mask_mode=3,
        ori_win_left=window - 1, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
        rope_head_dim=64, topk_value_mode=1,
    )
    spec = dict(
        T=T, query_dtype="bfloat16", heads_q=heads, heads_kv=1, head_dim=D,
        ori_kv_dtype="FP8 E4M3FN (544B record)", cmp_kv_dtype="FP4 E2M1 (320B record)",
        kv_len=kv_len, cmp_len=cmp_len, page_size=page, window=window, topk=topk,
        cmp_ratio=cmp_ratio, layout_q="TND", layout_kv="PA_BBND",
        sinks=True, mask=dict(ori_mask_mode=4, ori_win_left=window - 1,
                              ori_win_right=0, cmp_mask_mode=3),
        topk_value_mode=1, scenario="SWA+DSA / CSA",
        n_ori_pages=n_ori_pages, n_cmp_pages=n_cmp_pages,
    )
    return args, options, spec


def stats(values, unit="us"):
    s = sorted(values)
    n = len(s)
    scale = 1.0 if unit == "us" else 1000.0
    suffix = "us" if unit == "us" else "ms"
    return {
        "unit": suffix,
        "n": n,
        "min": round(s[0] / scale, 4),
        "p50": round(s[n // 2] / scale, 4),
        "mean": round(statistics.fmean(s) / scale, 4),
        "p90": round(s[min(n - 1, int(0.9 * n))] / scale, 4),
        "max": round(s[-1] / scale, 4),
    }


def parse_outputs(prof_dir, calls):
    """解析 profiler 导出的 csv，返回按 kernel / operator 的 device 耗时。

    calls 为被采集的调用次数。graph.replay 的 kernel 可能被 profiler 归到同一
    Step Id，故主口径用 sum(Duration)/calls，per-step 分组仅作 eager 参考。
    """
    outs = glob.glob(os.path.join(prof_dir, "*", "ASCEND_PROFILER_OUTPUT"))
    if not outs:
        raise RuntimeError("profiler 未导出 ASCEND_PROFILER_OUTPUT: " + prof_dir)
    out = sorted(outs)[-1]
    kcsv = os.path.join(out, "kernel_details.csv")
    ocsv = os.path.join(out, "operator_details.csv")
    with open(kcsv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    steps, kernels = {}, {}
    for r in rows:
        d = float(r["Duration(us)"])
        steps[r["Step Id"]] = steps.get(r["Step Id"], 0.0) + d
        k = kernels.setdefault(r["Name"], {"type": r["Type"], "durations": []})
        k["durations"].append(d)
    total = sum(sum(v["durations"]) for v in kernels.values())
    kernel_stats = []
    for name, v in kernels.items():
        ds = v["durations"]
        kernel_stats.append(dict(
            name=name, type=v["type"], count=len(ds),
            total_us=round(sum(ds), 4), avg_us=round(statistics.fmean(ds), 4),
            min_us=round(min(ds), 4), max_us=round(max(ds), 4),
            ratio_pct=round(100.0 * sum(ds) / total, 3) if total else 0.0,
        ))
    kernel_stats.sort(key=lambda x: -x["total_us"])
    op_total = None
    if os.path.exists(ocsv):
        with open(ocsv, newline="", encoding="utf-8") as f:
            orows = list(csv.DictReader(f))
        vals = []
        for r in orows:
            try:
                vals.append(float(r.get("Device Total Duration(us)", 0) or 0))
            except ValueError:
                pass
        if vals:
            op_total = dict(sum_us=round(sum(vals), 4), max_us=round(max(vals), 4),
                            rows=len(orows))
    total_us = sum(float(r["Duration(us)"]) for r in rows)
    return dict(
        profiler_output=out,
        kernel_details_csv=kcsv,
        kernel_count=len(rows),
        calls=calls,
        device_kernel_total_us=round(total_us, 4),
        per_call_device_kernel_total_us=round(total_us / calls, 4),
        per_call_device_kernel_total_ms=round(total_us / calls / 1000.0, 6),
        per_step_device_kernel_total_us=stats(list(steps.values())),
        per_step_device_kernel_total_ms=stats(list(steps.values()), "ms"),
        kernels=kernel_stats,
        operator_device_total_us=op_total,
    )


def collect(fn, steps, label):
    prof_dir = tempfile.mkdtemp(prefix="csa_prof_%s_" % label)
    ec = EC(profiler_level=P.ProfilerLevel.Level1,
            aic_metrics=P.AiCMetrics.AiCoreNone,
            export_type=[P.ExportType.Text])
    with P.profile(
        activities=[P.ProfilerActivity.CPU, P.ProfilerActivity.NPU],
        schedule=P.schedule(wait=0, warmup=0, active=steps, repeat=1),
        on_trace_ready=P.tensorboard_trace_handler(prof_dir, analyse_flag=True),
        experimental_config=ec,
    ) as prof:
        for _ in range(steps):
            fn()
            torch.npu.synchronize()
            prof.step()
    result = parse_outputs(prof_dir, steps)
    result["prof_dir"] = prof_dir
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20, help="profiler active steps (每次调用一步)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    ap.add_argument("--device", type=int, default=int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    ap.add_argument("--T", type=int, default=256)
    a = ap.parse_args()
    os.environ.setdefault("FLASHINFER_NPU_JIT_DISABLE", "0")

    device = torch.device("npu", a.device)
    torch.npu.set_device(device)
    args, options, spec = build_target(device, T=a.T)
    runner = get_global_registry().get(KERNEL_ID).runner

    # runner.prepare 记录的 stream_id 必须与采集/capture 所在 stream 一致，
    # 否则 _matching 为假，capture 期会直接报 "must be prepared" 错误。
    stream = torch.npu.Stream(device=device)
    modes = ("eager", "graph") if a.mode == "both" else (a.mode,)
    results, errors = {}, {}
    with torch.npu.stream(stream):
        t0 = time.perf_counter()
        out = runner(*args, **options)
        torch.npu.synchronize()
        compile_host_s = time.perf_counter() - t0
        assert tuple(out.shape) == tuple(args[0].shape)
        assert bool(torch.isfinite(out).all().item()), "输出含 NaN/Inf"

        # 正确性哨兵：payload 与稀疏索引变化必须反映到输出，避免采到空跑/固化结果
        base = out.clone()
        args[1].reshape(-1, 544)[:, :512].fill_(0x40)
        out_payload = runner(*args, **options)
        torch.npu.synchronize()
        payload_changed = not torch.equal(out_payload, base)
        base2 = out_payload.clone()
        args[4][:1, :].fill_(0)
        out_idx = runner(*args, **options)
        torch.npu.synchronize()
        index_changed = not torch.equal(out_idx, base2)
        assert payload_changed and index_changed, "计时前正确性哨兵失败"

        for _ in range(a.warmup):
            runner(*args, **options)
        torch.npu.synchronize()

        for mode in modes:
            fn = lambda: runner(*args, **options)
            if mode == "graph":
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
                    runner(*args, **options)
                stream.synchronize()
                fn = graph.replay
            try:
                results[mode] = collect(fn, a.steps, mode)
            except Exception as exc:
                errors[mode] = "%s: %s" % (type(exc).__name__, str(exc)[:300])

    record = dict(
        case=spec,
        environment=dict(torch=torch.__version__, torch_npu=torch_npu.__version__,
                         python=platform.python_version(), device=str(device),
                         device_name=str(torch.npu.get_device_name(a.device)),
                         ascend_home=os.environ.get("ASCEND_HOME_PATH", "")),
        method=dict(
            source="torch_npu.profiler (CANN profiling) -> ASCEND_PROFILER_OUTPUT/kernel_details.csv",
            metric="kernel_details.csv Duration(us); 主口径 = 总 Duration / 调用次数 (per_call)，"
                   "graph.replay 的 Step Id 分组不单独作为依据",
            steps=a.steps, warmup=a.warmup, modes=list(modes),
            note="首次 runner 调用含 JIT 编译，warmup 后才开始采集；非 Event 墙钟",
        ),
        correctness=dict(compile_host_s=round(compile_host_s, 3),
                         payload_change_reflected=payload_changed,
                         sparse_index_change_reflected=index_changed),
        profiling_device_time=results,
        errors=errors,
    )
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print("=== CSA target device time (profiling) ===")
    print("case:", json.dumps(spec, ensure_ascii=False))
    print("correctness:", record["correctness"])
    for mode, r in results.items():
        st = r["per_step_device_kernel_total_us"]
        print("[%s] per-call device kernel total = %.3f us (%.6f ms), kernels=%d, calls=%d"
              % (mode, r["per_call_device_kernel_total_us"],
                 r["per_call_device_kernel_total_ms"], r["kernel_count"], r["calls"]))
        print("    per-step grouping (eager 参考): min=%.3f p50=%.3f mean=%.3f p90=%.3f max=%.3f us"
              % (st["min"], st["p50"], st["mean"], st["p90"], st["max"]))
        print("    top kernels:", [(k["name"], k["count"], k["avg_us"], k["ratio_pct"])
                                  for k in r["kernels"][:6]])
        print("    operator_device_total_us:", r["operator_device_total_us"])
        print("    prof_dir:", r["prof_dir"])
    if errors:
        print("errors:", errors)
    print("saved:", RESULT)


if __name__ == "__main__":
    main()
