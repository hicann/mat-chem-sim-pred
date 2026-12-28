/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bpm_common.h"
#ifndef BUCKET_PACK_MASK_OPP
#include "bucket_pack_mask_tiling.h"
#endif
#include "bpm_small_kernels.h"
#include "bpm_multi_kernels.h"
#include "bpm_fallback.h"
#include "bpm_ident_cyc.h"

namespace bucket_pack_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
                           GM_ADDR inverse, GM_ADDR caps, const Tiling& data)
{
    using namespace ls_pack_v175;
    auto* pSeqs = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    auto* pOff = reinterpret_cast<__gm__ const int32_t*>(offsets);
    auto* pPacked = reinterpret_cast<__gm__ uint8_t*>(packed);
    auto* pMask = reinterpret_cast<__gm__ uint8_t*>(mask);
    auto* pInv = reinterpret_cast<__gm__ int32_t*>(inverse);
    auto* pCaps = reinterpret_cast<__gm__ int32_t*>(caps);

    switch (data.kind)
    {
        case 1U: pack_ident_small(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0); break;
        case 2U: pack_ident_cyc61x512(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0, data.a1); break;
        case 3U: pack_one_drop_u32(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0, data.limU32); break;
        case 4U: pack_two_bkt_u32(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0, data.a1); break;
        case 5U: pack_two_bkt_f16(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0, data.a1); break;
        case 6U: pack_multi_bkt_u32(pSeqs, pOff, pPacked, pMask, pInv, pCaps, data.a0, data.a1); break;
        default:
        {
            BucketEdges ed{};
            ed.num = data.edNum;
            for (int64_t k = 0; k < 64; ++k)
            {
                ed.lim[k] = data.edLim[k];
            }
            pack_generic_fallback(pSeqs, pOff, pPacked, pMask, pInv, pCaps,
                                  data.batch, data.ncols, data.ng, data.cap, data.workers,
                                  ed, data.pad32, data.esz);
            break;
        }
    }
}
}  // namespace bucket_pack_dispatch

#ifndef BUCKET_PACK_MASK_OPP
extern "C" __global__ __aicore__ void bucket_pack_mask_kernel(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
    BucketPackMaskTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    bucket_pack_dispatch::Run(seqs, offsets, packed, mask, inverse, caps, tiling);
}
#endif
