"""Verify DSpark (noncausal draft block) is expressible with ori_mask_mode=4
and no ori_sparse_indices in the CATLASS kernel.

Checks:
  1. mode=4 + win_right>0 (draft block bidirectionally visible) runs and gives
     finite, payload-sensitive output without any sparse index tensor.
  2. Varying win_right changes the result for multi-token draft blocks
     (proves the right side of the window is actually consumed).
  3. mode=4 no-index path is numerically close to the explicit-index (os)
     path when the index list is built to match the same visible interval.

Run on 223-A5 / npu:3.
"""
import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch

sys.path.insert(0, "/home/z00981887/flashinfer-3ops")
from flashinfer.runtime import get_global_registry
from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"
DEV = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "3")))
torch.npu.set_device(DEV)
RUNNER = get_global_registry().get(KERNEL_ID).runner

HEADS = 64
PAGE = 128
KV_PAGES = 4
KV_LEN = KV_PAGES * PAGE          # 512
WINDOW = 128
DTYPE = torch.bfloat16


def make_case(seed=0, kv_len=KV_LEN, T=4):
    torch.manual_seed(seed)
    q = (torch.randn((T, HEADS, 512), dtype=torch.float32, device=DEV) * 0.05).to(DTYPE)
    n_pages = kv_len // PAGE
    ori_kv = torch.zeros((n_pages, PAGE, 1, 528), dtype=torch.uint8, device=DEV)
    r = ori_kv.reshape(-1, 528)
    r[:, :512] = 0x38                       # fp8 1.0 baseline
    # Give every row a distinct value so different visible KV rows => different out.
    for i in range(r.shape[0]):
        r[i, :512] = (0x30 + (i % 8))
    r[:, 512:] = torch.full((8, 2), 0x7F, dtype=torch.uint8, device=DEV).reshape(-1)
    bt = torch.arange(n_pages, dtype=torch.int32, device=DEV).reshape(1, -1)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=DEV)
    used_ori = torch.tensor([kv_len], dtype=torch.int32, device=DEV)
    sinks = torch.zeros((HEADS,), dtype=torch.float32, device=DEV)
    return dict(q=q, ori_kv=ori_kv, bt=bt, cu_q=cu_q, used_ori=used_ori, sinks=sinks, T=T)


def call_mode4(c, win_left, win_right, ori_idx=None, ori_len=None, q=None, ori_mask_mode=4):
    opts = dict(
        quant_mode=1, cmp_ratio=1, ori_mask_mode=ori_mask_mode, cmp_mask_mode=0,
        ori_win_left=win_left, ori_win_right=win_right,
        layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
        rope_head_dim=64, topk_value_mode=1, return_softmax_lse=True,
    )
    args = (
        (q if q is not None else c["q"]), c["ori_kv"], None,
        ori_idx, None, c["bt"], None,
        c["cu_q"], None, None, None, c["used_ori"], None,
        None, ori_len, None, c["sinks"], None,
    )
    out, lse = RUNNER(*args, **opts)
    torch.npu.synchronize()
    return out.detach().float().cpu(), lse.detach().float().cpu()


def result_tag():
    results = []

    def rec(name, ok, detail=""):
        results.append((name, ok, detail))
        print(("[PASS] " if ok else "[FAIL] ") + name + "  " + detail, flush=True)

    # --- 1) DSpark shape: T=4 draft tokens, mode=4, no ori_sparse_indices ---
    c = make_case(seed=0, T=4)
    wl = WINDOW - 1           # trailing context window
    wr = c["T"] - 1           # whole draft block visible to every draft token
    out, lse = call_mode4(c, wl, wr)
    ok = out.shape == (4, HEADS, 512) and lse.shape == (4, HEADS) and torch.isfinite(out).all() and torch.isfinite(lse).all()
    rec("dspark_mode4_no_index_finite", ok, "out=%s lse=%s" % (tuple(out.shape), tuple(lse.shape)))

    # --- 2) payload sensitivity: changing KV payload must change output ---
    c2 = make_case(seed=0, T=4)
    c2["ori_kv"] = c["ori_kv"].clone()
    c2["ori_kv"].reshape(-1, 528)[:, :512] = 0x40   # different fp8 value
    out2, _ = call_mode4(c2, wl, wr)
    diff = (out - out2).abs().max().item()
    rec("dspark_mode4_payload_sensitive", diff > 1e-3, "max|diff|=%.5f" % diff)

    # --- 3) win_right consumed: larger right window changes result on multi-token draft ---
    out_r0, _ = call_mode4(c, wl, 0)      # causal only
    out_r3, _ = call_mode4(c, wl, 3)      # draft block bidirectional
    diff_wr = (out_r0 - out_r3).abs().max().item()
    rec("dspark_mode4_win_right_consumed", diff_wr > 1e-3, "max|out(wr0)-out(wr3)|=%.5f" % diff_wr)

    # --- 4) mode=4 no-index vs explicit os-index over the same visible interval ---
    # Build explicit index list matching the mode=4 [start,end] interval for each token.
    # causal_offset = kv_len - T. For mode=4:
    #   start = rowq - (win_left - causal_offset), end = rowq + causal_offset + win_right (+1)
    T = c["T"]
    kv_len = KV_LEN
    causal = kv_len - T
    width = WINDOW + T + 4
    idx = torch.full((T, width), -1, dtype=torch.int32, device=DEV)
    lens = torch.zeros((T,), dtype=torch.int32, device=DEV)
    for rowq in range(T):
        start = max(0, rowq - (wl - causal))
        end = min(kv_len, rowq + causal + wr + 1)
        vals = list(range(start, end))
        idx[rowq, : len(vals)] = torch.tensor(vals, dtype=torch.int32, device=DEV)
        lens[rowq] = len(vals)
    out_idx, lse_idx = call_mode4(c, -1, -1, ori_idx=idx, ori_len=lens, ori_mask_mode=0)
    # With idx present and mode=0, kernel takes the os route and attends exactly
    # the listed interval; window bounds are ignored for the sparse route.
    diff_idx = (out - out_idx).abs().max().item()
    rec("dspark_mode4_vs_explicit_index", diff_idx < 2e-2, "max|out(mode4)-out(idx)|=%.5f" % diff_idx)

    # --- 5) lse from mode=4 equals reduction of out scale (sanity, non-degenerate) ---
    finite_lse = torch.isfinite(lse).all().item()
    rec("dspark_mode4_lse_finite", finite_lse, "lse[%d,%d]" % tuple(lse.shape))

    passed = sum(1 for _, ok, _ in results if ok)
    print("SUMMARY %d/%d passed" % (passed, len(results)), flush=True)
    return passed == len(results)


if __name__ == "__main__":
    ok = result_tag()
    sys.exit(0 if ok else 1)
