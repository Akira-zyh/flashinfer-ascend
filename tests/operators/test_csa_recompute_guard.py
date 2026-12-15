"""CSA online-softmax replay regression (Ascend 950DT / 507011 class).

The synthetic case matches the reported CSA setup: B=64, q_span=4, TND/PA_BBND,
544B original records page 128, 320B compressed records page 64, ratio=2,
window=128, topk=512, mask 4/0, sinks=0, scale=1/sqrt(512).  Original KV
dequantizes to 1 and compressed KV to 0.25; only the constant Q changes.
Scores above |32| enter the online-softmax replay branch.
"""
import math
import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import pytest
import torch
import torch_npu  # noqa: F401

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import kernels as K

B = 64
Q_SPAN = 4
HEADS = 64
HEAD_DIM = 512
ORI_PAGE = 128
CMP_PAGE = 64
TOPK = 512
WINDOW = 128
RATIO = 2
SCALE = 1.0 / math.sqrt(HEAD_DIM)
ORI_START = 131076
ROWS = B * Q_SPAN


def _clear():
    for name in (
        "_EXECUTOR_CACHE", "_LAUNCH_PLAN", "_CU_CACHE", "_INT_LIST_CACHE",
        "_PAGE_CACHE", "_REMAP_CACHE", "_OUT_POOL", "_LSE_POOL", "_SCRATCH",
        "_SMALL_HEAD_SCRATCH",
    ):
        cache = getattr(K, name, None)
        if cache is not None:
            cache.clear()


def _case(device, q_value=1.5, mixed=False):
    lengths = torch.arange(B, dtype=torch.int32, device=device) + ORI_START
    cmp_lengths = lengths // RATIO
    n_ori_pages = (int(lengths.max().item()) + ORI_PAGE - 1) // ORI_PAGE
    n_cmp_pages = (int(cmp_lengths.max().item()) + CMP_PAGE - 1) // CMP_PAGE

    ori = torch.zeros((n_ori_pages, ORI_PAGE, 1, 544), dtype=torch.uint8, device=device)
    rec = ori.reshape(-1, 544)
    rec[:, :512].fill_(0x38)  # E4M3FN 1.0
    rec[:, 512:].copy_(torch.tensor((0x80, 0x3F), dtype=torch.uint8, device=device).repeat(16))

    cmp = torch.zeros((n_cmp_pages, CMP_PAGE, 1, 320), dtype=torch.uint8, device=device)
    crec = cmp.reshape(-1, 320)
    crec[:, :256].fill_(0x11)  # FP4 E2M1 0.5
    crec[:, 256:].copy_(torch.tensor((0x00, 0x3F), dtype=torch.uint8, device=device).repeat(32))  # BF16 0.5

    ori_bt = torch.arange(n_ori_pages, dtype=torch.int32, device=device).unsqueeze(0).repeat(B, 1)
    cmp_bt = torch.arange(n_cmp_pages, dtype=torch.int32, device=device).unsqueeze(0).repeat(B, 1)
    q = torch.full((ROWS, HEADS, HEAD_DIM), float(q_value), dtype=torch.bfloat16, device=device)
    if mixed:
        vals = torch.tensor((0.25, 1.45, -1.5, 1.35, -1.35, 2.0, 0.75, -0.5),
                            dtype=torch.float32, device=device)
        row_q = vals[torch.arange(ROWS, device=device) % vals.numel()]
        q = row_q[:, None, None].expand(ROWS, HEADS, HEAD_DIM).to(torch.bfloat16).contiguous()

    idx = (torch.arange(TOPK, dtype=torch.int32, device=device).unsqueeze(0)
           + torch.arange(ROWS, dtype=torch.int32, device=device).unsqueeze(1) * 17) % 65536
    return dict(
        q=q,
        quant_mode=1,
        ori_kv=ori,
        cmp_kv=cmp,
        cmp_sparse_indices=idx,
        ori_block_table=ori_bt,
        cmp_block_table=cmp_bt,
        cu_seqlens_q=torch.arange(B + 1, dtype=torch.int32, device=device) * Q_SPAN,
        seqused_q=torch.full((B,), Q_SPAN, dtype=torch.int32, device=device),
        seqused_ori_kv=lengths,
        seqused_cmp_kv=cmp_lengths,
        cmp_topk_length=torch.full((ROWS,), TOPK, dtype=torch.int32, device=device),
        sinks=torch.zeros((HEADS,), dtype=torch.float32, device=device),
        softmax_scale=SCALE,
        cmp_ratio=RATIO,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=WINDOW - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        topk_value_mode=1,
    )


def _expected(q_value):
    so = q_value * HEAD_DIM * SCALE
    sc = so * 0.25
    wo = math.exp(min(so, 700.0)) * WINDOW
    wc = math.exp(min(sc, 700.0)) * TOPK
    return (wo + 0.25 * wc) / (wo + wc + 1.0)


def _call(kw):
    out = K.run_records(**kw)
    return out[0] if isinstance(out, (tuple, list)) else out


def _graph_call(kw, repeats):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(2):
            _call(kw)
        stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
        out = _call(kw)
    stream.synchronize()
    for _ in range(repeats):
        graph.replay()
        stream.synchronize()
    return out


def _device():
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    return device


def _assert_output(out, exp_rows):
    assert bool(torch.isfinite(out).all().item()), "CSA replay output contains NaN/Inf"
    means = out.float().mean(dim=(1, 2)).cpu().tolist()
    assert len(means) == len(exp_rows)
    assert max(abs(a - b) for a, b in zip(means, exp_rows)) < 0.01


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("q_value", [0.25, 1.35, 1.45, -1.35, -1.5, 2.0])
def test_csa_online_softmax_replay_scores(q_value, monkeypatch):
    """Scores on both sides of |32| must stay finite and match the analytic value."""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    _clear()
    kw = _case(_device(), q_value=q_value)
    out = _call(kw)
    torch.npu.synchronize()
    _assert_output(out, [_expected(q_value)] * ROWS)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_csa_online_softmax_replay_mixed_rows(monkeypatch):
    """Mixed positive, negative and replay-triggering rows must all be correct."""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    _clear()
    kw = _case(_device(), mixed=True)
    vals = kw["q"][:, 0, 0].float().cpu().tolist()
    out = _call(kw)
    torch.npu.synchronize()
    _assert_output(out, [_expected(v) for v in vals])


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_csa_online_softmax_replay_graph(monkeypatch):
    """NPUGraph capture/replay must not re-enter the 507011 class failure."""
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    _clear()
    kw = _case(_device(), q_value=1.5)
    out = _graph_call(kw, repeats=8)
    _assert_output(out, [_expected(1.5)] * ROWS)
