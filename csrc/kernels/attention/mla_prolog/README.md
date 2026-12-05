# MlaProlog

DS4.1 MLA prolog 融合算子。一次 launch 完成 Q/KV 双投影、双 RMSNorm、Q 侧动态
INT8 量化、INT8 GEMM、partial RoPE，并把 KV 行原地 scatter 到分页 `kv_cache`。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.attention.mla_prolog import mla_prolog

q, qr = mla_prolog(
    x, w_qa, w_qb, w_kv,
    norm_weight_qa, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    q_out=None, qr_out=None,
    *,
    rms_norm_eps=1e-6,
    q_head_num=64,
    w_qb_dscale=None,
    backend=None,
    kernel_id=None,
)
```

## 形状与约束

- 固定维度：

  - `HIDDEN = 5120`
  - `Q_LORA = 1280`
  - `KV_LORA = 512`
  - `HEAD_DIM = 512`
  - `NOPE_DIM = 448`
  - `ROPE_DIM = 64`


## 功能说明

伪代码如下：

```text
mla_prolog(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
           rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale,
           eps, q_head_num):
    qr = rmsnrom(x @ w_qa^T).to(bf16)
    q8 = quant_int8(qr)
    q = q8 @ w_qb
    q  = rope(q).to(bf16)
    kv = rmsnrom(x @ w_kv^T).to(bf16)
    kv = rope(kv)
    kv_cache = scatter_update(kv)

    return q, qr
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | token block，`1 ≤ T ≤ 65536` |
| `w_qa` | `[1280, 5120]` | BF16 | ND / NZ| Q-LoRA A 权重；NZ 为同一逻辑形状的 FRACTAL_NZ 存储 |
| `w_qb` | `[q_head_num*16, 80, 16, 32]` | INT8 | NZ | Q-LoRA B 权重，逻辑形状 `[1280, q_head_num*512]` |
| `w_kv` | `[512, 5120]` | BF16 | ND / NZ | KV 投影权重；NZ 为同一逻辑形状的 FRACTAL_NZ 存储 |
| `norm_weight_qa` | `[1280]` | BF16 | ND | Q 分支 RMSNorm affine weight |
| `norm_weight_kv` | `[512]` | BF16 | ND | KV 分支 RMSNorm affine weight |
| `rope_sin` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE sin |
| `rope_cos` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE cos |
| `cache_index` | `[T, 2]` | INT32 | ND | 每行 `(page, block)`，page ∈ [0,P)，block ∈ [0,B) |
| `kv_cache` | `[P, B, 1, 512]` | BF16 | ND | 分页 KV cache |
| `w_qb_dscale` | `[q_head_num*512]` | BF16 | ND | INT8 权重的 per-output-channel 反量化 scale |


### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_out` | `[T, q_head_num, 512]` | BF16 | ND | Q 输出，最后 64 维已做 RoPE |
| `qr_out` | `[T, 1280]` | BF16 | ND | `q_norm(wq_a(x))`|

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `rms_norm_eps` | float64（ACLNN） | `1e-6` | - |
| `q_head_num` | int64 | `64` | `1 ≤ q_head_num ≤ 64`，必须是整数 |
