/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mla_prolog_tiling_data.h
 * \brief POD tiling payload shared by host tiling and the device entry.
 *
 * The offsets mirror the standalone MakeWorkspaceLayout. Workspace passed to
 * the entry is the framework workspace (CANN system prefix + user part); the
 * device entry calls GetUserWorkspace before applying these offsets.
 */

#ifndef MLA_PROLOG_TILING_DATA_H
#define MLA_PROLOG_TILING_DATA_H

#include <cstdint>

struct MlaPrologTilingData {
    // Layout version 7 makes the cache page stride a runtime value: kv_cache
    // is [P, cacheRows, kKv] with P/cacheRows chosen by the caller. Version 6
    // added the weightNz flag, version 5 removed the update_kv_cache scalar
    // (the fused cache scatter is the only KV write path). The device entry
    // rejects any other version so a stale host/device pair cannot
    // misinterpret the payload.
    uint32_t version;
    uint32_t t;
    uint32_t aicNum;
    uint32_t projectionSplits;
    uint32_t narrowM;
    // 1 when w_qa/w_kv are BF16 FRACTAL_NZ, 0 for plain ND [N, K] weights.
    uint32_t weightNz;
    // Local Q head count in [1,64] (TP shard size); Q-B output channels are
    // headNum * 512 and q_output is [t, headNum, 512].
    uint32_t headNum;
    // Token slots per kv_cache page (kv_cache dim 1), used as the page stride.
    uint32_t cacheRows;
    // FP32 RMSNorm epsilon parsed from the rms_norm_eps OpDef attribute;
    // applied to both the Q and KV branches. Always finite and > 0.
    float rmsNormEps;
    uint32_t qaOffset;
    uint32_t qaBytes;
    uint32_t kvOffset;
    uint32_t kvBytes;
    uint32_t kvNormOffset;
    uint32_t kvNormBytes;
    uint32_t qInt8Offset;
    uint32_t qInt8Bytes;
    uint32_t qScaleOffset;
    uint32_t qScaleBytes;
    uint32_t wScaleFpOffset;
    uint32_t wScaleFpBytes;
    uint32_t qmmOffset;
    uint32_t qmmBytes;
    uint32_t totalBytes;
    uint64_t hardwareSyncAddr;
};

#endif // MLA_PROLOG_TILING_DATA_H
