"""mqsfm 接口契约(host 侧，无需 NPU)。

覆盖本次接口调整的三条语义：
  * FlashMLA 对齐：ori_mask_mode=0 全量可见、=3 causal 时窗口参数无效（归一到 -1），
    只有 mode=4 才保留窗口边界；
  * lse 形状契约：TND / BSND 都归一到 [total_rows, heads]，与 FlashMLA [s_q,h_q] 一致；
  * 对外 API 形态：只暴露 SWA + CSA 所需参数；quant_mode / rope_head_dim /
    topk_value_mode / ori_sparse_indices / ori_topk_length / metadata 已从接口去除，
    内部以固定值注入。

设备侧的真实 lse 数值与三场景（decode/prefill/draft）覆盖见
tests/operators/test_mqsfm_scenarios_npu.py（requires_soc Ascend950）。
"""
import inspect

import pytest

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K
from flashinfer.attention import catlass_mqsfm as API


def test_resolve_ori_window_mode0_ignores_window():
    """mode=0（全量可见）即便透传了窗口边界也必须归一为 -1。"""
    assert K.resolve_ori_window(0, 127, 0) == (0, -1, -1)
    assert K.resolve_ori_window(0, -1, -1) == (0, -1, -1)


def test_resolve_ori_window_mode3_ignores_window():
    """mode=3（causal）同样不吃窗口边界。"""
    assert K.resolve_ori_window(3, 127, 0) == (3, -1, -1)


def test_resolve_ori_window_mode4_keeps_window():
    """只有 mode=4（右对齐滑窗）保留并校验边界。"""
    assert K.resolve_ori_window(4, 127, 0) == (4, 127, 0)
    with pytest.raises(ValueError):
        K.resolve_ori_window(4, -1, 0)
    with pytest.raises(ValueError):
        K.resolve_ori_window(4, 127, -1)


def test_resolve_ori_window_rejects_bad_mode():
    with pytest.raises(ValueError):
        K.resolve_ori_window(1, -1, -1)


def test_normalize_mask_reuses_same_semantics():
    """host plan 的 normalize_mask 与执行入口共用同一窗口语义。"""
    assert K.normalize_mask(0, 3, 127, 0) == (0, 3, -1, -1)
    assert K.normalize_mask(4, 3, 127, 0) == (4, 3, 127, 0)


def test_lse_shape_contract_is_flat_rows_by_heads():
    """lse 分配处必须是 [total_rows, heads]，不再带长度为 1 的 batch 维。"""
    src = inspect.getsource(K.attention_run)
    assert "lse_shape = (total_rows, heads)" in src
    assert "(1, total_rows, heads)" not in src
    assert "(batch, 1, s1_len, heads)" not in src


def test_constant_and_internal_only_options_removed_from_api():
    """只支持 SWA+CSA：这 6 个常量/内部参数不再对外暴露。"""
    params = inspect.signature(API.mixed_quant_sparse_flash_mla).parameters
    for name in (
        "quant_mode", "rope_head_dim", "topk_value_mode",
        "ori_sparse_indices", "ori_topk_length", "metadata",
    ):
        assert name not in params, name
    # SWA + CSA 真正需要的数据参数仍在
    for name in ("q", "ori_kv", "cmp_kv", "cmp_sparse_indices",
                 "cmp_topk_length", "ori_block_table", "sinks"):
        assert name in params, name


def test_lse_flag_still_exposed():
    """lse 开关保留，默认关闭。"""
    params = inspect.signature(API.mixed_quant_sparse_flash_mla).parameters
    assert "return_softmax_lse" in params
    assert params["return_softmax_lse"].default is False
    src = inspect.getsource(API.mixed_quant_sparse_flash_mla)
    assert "return_softmax_lse" in src


def test_cmp_ratio_restricted_to_1_or_2():
    """host 契约把 cmp_ratio 收紧为 1/2（主线仅用这两档）。"""
    import torch
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla import operator as OP

    q = torch.zeros((1, 1, 512), dtype=torch.bfloat16)
    ori_kv = torch.zeros((1, 1, 1, 528), dtype=torch.uint8)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    used = torch.tensor([1], dtype=torch.int32)
    sinks = torch.zeros((1,), dtype=torch.float32)
    bt = torch.zeros((1, 1), dtype=torch.int32)
    common = dict(
        cmp_sparse_indices=None, ori_block_table=bt, cmp_block_table=None,
        cu_seqlens_q=cu_q, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None,
        seqused_q=None, seqused_ori_kv=used, seqused_cmp_kv=None,
        cmp_residual_kv=None, cmp_topk_length=None, sinks=sinks,
        ori_mask_mode=4, cmp_mask_mode=0, ori_win_left=0, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
    )
    assert OP.metadata_reason(q, ori_kv, None, cmp_ratio=1, **common) == "supported"
    assert OP.metadata_reason(q, ori_kv, None, cmp_ratio=2, **common) == "supported"
    assert OP.metadata_reason(q, ori_kv, None, cmp_ratio=0, **common) == "cmp_ratio must be 1 or 2"
    assert OP.metadata_reason(q, ori_kv, None, cmp_ratio=3, **common) == "cmp_ratio must be 1 or 2"


def test_os_ocs_hca_routes_rejected_by_host_contract():
    """OS/OCS/HCA 在 host contract 显式拒绝；只保留 SWA + CSA。"""
    import torch
    from flashinfer.operators.attention.mixed_quant_sparse_flash_mla import operator as OP

    q = torch.zeros((1, 1, 512), dtype=torch.bfloat16, device="meta")
    ori_kv = torch.zeros((1, 1, 1, 528), dtype=torch.uint8, device="meta")
    cmp_kv = torch.zeros((1, 1, 1, 288), dtype=torch.uint8, device="meta")
    bt = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    cmp_bt = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device="meta")
    used = torch.tensor([1], dtype=torch.int32, device="meta")
    sinks = torch.zeros((1,), dtype=torch.float32, device="meta")
    ori_idx = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    cmp_idx = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    quant = dict(quant_mode=1, cmp_ratio=1)
    attrs = dict(
        ori_mask_mode=4, cmp_mask_mode=0, ori_win_left=0, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", softmax_scale=None,
        rope_head_dim=64, topk_value_mode=1,
    )

    os_reason = OP._contract(
        q, ori_kv, None, ori_idx, None, bt, None, cu_q, None, None,
        None, used, None, None, None, None, sinks, quant, attrs,
    )
    assert "ori_sparse_indices is not supported" in os_reason

    hca_reason = OP._contract(
        q, ori_kv, cmp_kv, None, None, bt, cmp_bt, cu_q, None, None,
        None, used, used, None, None, None, sinks, quant, attrs,
    )
    assert "HCA route is not supported" in hca_reason

    assert K.select_mode(None, None, False) == "swa"
    assert K.select_mode(None, cmp_idx, True) == "csa"
    with pytest.raises(ValueError, match="HCA route removed"):
        K.select_mode(None, None, True)

    for removed in (
        "sparse_flash_mla_hca_kernel", "sparse_flash_mla_rolling_hca_kernel",
        "sparse_flash_mla_ori_sparse_kernel", "sparse_flash_mla_ori_cmp_sparse_kernel",
        "_os_via_csa_args", "_os_records_ok",
    ):
        assert not hasattr(K, removed), removed


def test_adapter_forwards_window_only_for_mode4():
    """adapter 源码里窗口透传受 ori_mask_mode==4 保护。"""
    import os
    adapter_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "..", "..", "mqsfm_catlass_adapter.py",
    )
    # 测试位于仓库 tests/operators 下；adapter 在使用时由集成侧提供，
    # 这里只检查同目录副本（若存在）。
    candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "mqsfm_catlass_adapter.py")),
        "/d/code/agent-work/fix-pr46/mqsfm_catlass_adapter.py",
    ]
    for path in candidates:
        if os.path.exists(path):
            src = open(path, encoding="utf-8").read()
            assert "if ori_mask_mode == 4:" in src
            return
    pytest.skip("adapter 文件不在测试环境内")
