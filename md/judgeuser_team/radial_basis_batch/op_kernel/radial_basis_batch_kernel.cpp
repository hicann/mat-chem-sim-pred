/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_OPP_BUILD
#include <algorithm>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "../op_host/rbf_common_types.h"
#include "rbf_common.h"
#include "regime_tiny.h"
#include "regime_stream.h"
#include "regime_general.h"

namespace {

struct RbfHostParams {
    int64_t totalSlots;
    int64_t nBasis;
    int64_t pOrder;
    int32_t dtype;
    int64_t elemBytes;
    int64_t slotBytes;
    int64_t maxCores;
    float rC;
    float rMin;
    double spanD;
    double scaleD;
    float negSpInvRc;
    float invSpan;
};

bool TryLaunchRbfStream(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.dtype != 0 || p.nBasis != 8 || p.totalSlots <= 1024 || p.pOrder <= 0 || p.pOrder > 65535) {
        return false;
    }
    constexpr int64_t kAlign16 = 16;
    const int64_t numGroups = (p.totalSlots + kAlign16 - 1) / kAlign16;
    const int64_t ioBytes = p.totalSlots * (4 + 4 + 32);
    constexpr int64_t kWarmL2Cap = 48LL << 20;
    int64_t blockNum = (ioBytes <= kWarmL2Cap && p.maxCores > 28) ? 28 : p.maxCores;
    if (blockNum > numGroups) blockNum = numGroups;
    if (blockNum < 1) blockNum = 1;
    const int64_t grpPerCore = numGroups / blockNum;
    const int64_t grpRem = numGroups % blockNum;
    if (grpPerCore > 0xFFFFFFFFLL || grpRem > 0xFFFFLL) {
        return false;
    }
    const uint32_t packedPRem = (static_cast<uint32_t>(p.pOrder) & 0xFFFFU) |
                                (static_cast<uint32_t>(grpRem) << 16U);
    const double rcD = static_cast<double>(p.rC);
    const double rc2D = rcD * rcD;
    const float cEnv5Raw = static_cast<float>(-p.scaleD / ((rc2D * rc2D) * rcD));
    rbf_stream_nb8_f32_kernel<<<static_cast<uint32_t>(blockNum), nullptr, stream>>>(
        d, idx, rbf, p.totalSlots, static_cast<uint32_t>(grpPerCore), packedPRem,
        p.rC, p.rMin, p.negSpInvRc, p.invSpan, cEnv5Raw);
    return true;
}

bool TryLaunchRbfNb8Tiny(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    const bool aligned8 = ((p.totalSlots & 7) == 0);
    if (p.pOrder == 5) {
        if (p.totalSlots <= 8) {
            const double rcPow5 = std::pow(static_cast<double>(p.rC), 5.0);
            const double deltaZero = 0.8 * std::pow(1.17549435e-38 * p.spanD * rcPow5 / (2.0 * p.scaleD), 1.0 / 6.0);
            const float rZero = static_cast<float>(static_cast<double>(p.rC) - deltaZero);
            rbf_micro_nb8_tiny8_p5_f32_kernel<<<1U, nullptr, stream>>>(
                d, idx, rbf, static_cast<uint32_t>(p.totalSlots),
                p.rC, p.rMin, p.negSpInvRc, p.invSpan, rZero);
            return true;
        }
        if (aligned8 && p.totalSlots <= 16) {
            rbf_micro_nb8_tiny16_p5_f32_kernel<<<1U, nullptr, stream>>>(
                d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
            return true;
        }
        if (aligned8 && p.totalSlots <= 64) {
            rbf_micro_nb8_mid64_p5_f32_kernel<<<1U, nullptr, stream>>>(
                d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
            return true;
        }
        if (aligned8 && p.totalSlots <= 256 && p.maxCores >= 2) {
            const uint32_t halfBlks = static_cast<uint32_t>(p.totalSlots) >> 4U;
            const uint32_t remBlks = (static_cast<uint32_t>(p.totalSlots) >> 3U) - halfBlks;
            rbf_micro_nb8_2c_p5_f32_kernel<<<2U, nullptr, stream>>>(
                d, idx, rbf, (halfBlks << 16U) | remBlks, p.rC, p.rMin, p.negSpInvRc, p.invSpan);
            return true;
        }
    }
    if (p.pOrder == 4 && aligned8 && p.totalSlots <= 64) {
        rbf_micro_nb8_p4_f32_kernel<<<1U, nullptr, stream>>>(
            d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
        return true;
    }
    return false;
}

uint32_t FloatToBits(float v)
{
    uint32_t bits = 0U;
    const auto* src = reinterpret_cast<const uint8_t*>(&v);
    std::copy_n(src, sizeof(uint32_t), reinterpret_cast<uint8_t*>(&bits));
    return bits;
}

bool TryLaunchRbfNb2P5(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.nBasis != 2 || p.pOrder != 5 || ((p.totalSlots & 7) != 0) || p.totalSlots > 32) {
        return false;
    }
    const double uMinD = 1.0 - static_cast<double>(p.rMin) / static_cast<double>(p.rC);
    const double u2D = (uMinD > 0.0) ? (uMinD * uMinD) : 0.0;
    const float f1Rmin = static_cast<float>(p.scaleD * (u2D * u2D) * ((uMinD > 0.0) ? uMinD : 0.0));
    const float f2Rmin = f1Rmin + f1Rmin;
    const uint64_t f12Bits = static_cast<uint64_t>(FloatToBits(f1Rmin)) |
                             (static_cast<uint64_t>(FloatToBits(f2Rmin)) << 32U);
    rbf_micro_nb2_p5_f32_kernel<<<1U, nullptr, stream>>>(
        d, idx, rbf, static_cast<uint32_t>(p.totalSlots), f12Bits, p.rC, p.rMin, p.negSpInvRc, p.invSpan);
    return true;
}

bool TryLaunchRbfPack16(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.nBasis < 9 || p.nBasis > 15 || p.pOrder != 5 || p.totalSlots < 8) {
        return false;
    }
    const uint32_t packBlk = static_cast<uint32_t>((p.totalSlots + 63) >> 6);
    if (packBlk < 1U || packBlk > 5U || static_cast<int64_t>(packBlk) > p.maxCores) {
        return false;
    }
    const uint32_t packedMeta = static_cast<uint32_t>(p.totalSlots) | (static_cast<uint32_t>(p.nBasis) << 16U);
    rbf_micro_pack16_p5_f32_kernel<<<packBlk, nullptr, stream>>>(
        d, idx, rbf, packedMeta, p.rC, p.rMin, p.negSpInvRc, p.invSpan);
    return true;
}

bool TryLaunchRbfTinyF32(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.dtype != 0 || p.totalSlots > static_cast<int64_t>(NsRadialBasis::kGenMaxSlots) || p.pOrder <= 0) {
        return false;
    }
    if (p.nBasis == 8 && TryLaunchRbfNb8Tiny(d, idx, rbf, stream, p)) {
        return true;
    }
    if (p.nBasis == 1 && p.pOrder == 5 && ((p.totalSlots & 7) == 0) && p.totalSlots <= 64) {
        rbf_micro_nb1_p5_f32_kernel<<<1U, nullptr, stream>>>(
            d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
        return true;
    }
    if (TryLaunchRbfNb2P5(d, idx, rbf, stream, p)) {
        return true;
    }
    return TryLaunchRbfPack16(d, idx, rbf, stream, p);
}

bool TryLaunchRbfNb16Mc(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.totalSlots > 1280 || p.spanD < 1.0e-3 || static_cast<double>(p.rC) > 100.0) {
        return false;
    }
    const int64_t blockNum = (p.totalSlots > 512 && p.maxCores >= 4) ? 4 : ((p.maxCores >= 2) ? 2 : 1);
    const int64_t numG = p.totalSlots >> 3;
    const int64_t q = numG / blockNum;
    const int64_t rem = numG - q * blockNum;
    const int64_t maxSlotsPerCore = (q + ((rem > 0) ? 1 : 0)) << 3;
    if (q < 25 || maxSlotsPerCore > static_cast<int64_t>(NsRadialBasis::kGenMaxSlots)) {
        return false;
    }
    const double rcD = static_cast<double>(p.rC);
    const double rc2D = rcD * rcD;
    const float cEnv5Raw = static_cast<float>(-p.scaleD / ((rc2D * rc2D) * rcD));
    const uint32_t packedQRem = static_cast<uint32_t>(q) | (static_cast<uint32_t>(rem) << 16U);
    rbf_micro_nb16_mc_p5_f32_kernel<<<static_cast<uint32_t>(blockNum), nullptr, stream>>>(
        d, idx, rbf, packedQRem, p.rC, p.rMin, p.invSpan, cEnv5Raw);
    return true;
}

bool TryLaunchRbfNb16(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    if (p.nBasis != 16 || p.pOrder != 5) {
        return false;
    }
    if (p.dtype == 1 && p.totalSlots <= static_cast<int64_t>(NsRadialBasis::kGenMaxSlots) &&
        ((p.totalSlots & 15) == 0)) {
        const uint32_t f16Blk = static_cast<uint32_t>((p.totalSlots + 63) >> 6);
        if (f16Blk >= 1U && f16Blk <= 5U && static_cast<int64_t>(f16Blk) <= p.maxCores) {
            rbf_micro_nb16_p5_f16_kernel<<<f16Blk, nullptr, stream>>>(
                d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
            return true;
        }
    }
    if (p.dtype != 0 || ((p.totalSlots & 7) != 0)) {
        return false;
    }
    if (p.totalSlots <= 64) {
        rbf_micro_nb16_1c_p5_f32_kernel<<<1U, nullptr, stream>>>(
            d, idx, rbf, static_cast<uint32_t>(p.totalSlots), p.rC, p.rMin, p.negSpInvRc, p.invSpan);
        return true;
    }
    return TryLaunchRbfNb16Mc(d, idx, rbf, stream, p);
}

void LaunchRbfGeneral(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, aclrtStream stream, const RbfHostParams& p)
{
    int64_t g = p.slotBytes;
    int64_t a = 32;
    while (a != 0) {
        const int64_t rem = g % a;
        g = a;
        a = rem;
    }
    const int64_t safeG = (g > 0) ? g : 1;
    const int64_t slotAlign = 32 / safeG;
    const int64_t safeAlign = (slotAlign > 0) ? slotAlign : 1;
    const int64_t numGroups = (p.totalSlots + safeAlign - 1) / safeAlign;
    int64_t blockNum = 1;
    if (p.totalSlots > static_cast<int64_t>(NsRadialBasis::kGenMaxSlots)) {
        const int64_t ioBytes = p.totalSlots * (p.elemBytes + 4 + p.slotBytes);
        constexpr int64_t kWarmL2Limit = 64LL << 20;
        const int64_t coreCap = (ioBytes <= kWarmL2Limit && p.maxCores > 24) ? 24 : p.maxCores;
        blockNum = (numGroups < coreCap) ? numGroups : coreCap;
    }
    if (blockNum < 1) blockNum = 1;
    rbf_general_kernel<<<static_cast<uint32_t>(blockNum), nullptr, stream>>>(
        d, idx, rbf, p.totalSlots, safeAlign, p.dtype, static_cast<uint32_t>(p.nBasis),
        static_cast<int32_t>(p.pOrder), static_cast<uint32_t>(blockNum),
        p.rC, p.rMin, p.negSpInvRc, p.invSpan);
}

}  // namespace

extern "C" void run_kernel(
    GM_ADDR d, const TensorGroupInfo& info_d, GM_ADDR idx, const TensorGroupInfo& info_idx,
    GM_ADDR rbf, const TensorGroupInfo& info_rbf, int64_t availableCoreNum,
    aclrtStream stream, float r_c, float r_min, int64_t N_b, int64_t p)
{
    (void)info_idx;
    (void)info_rbf;
    if (info_d.numTensors <= 0 || info_d.tensors == nullptr || info_d.tensors[0].shape == nullptr) return;
    int64_t totalSlots = 1;
    for (int64_t i = 0; i < info_d.tensors[0].numDims; ++i) totalSlots *= info_d.tensors[0].shape[i];
    if (totalSlots <= 0 || N_b <= 0) return;
    int64_t maxCores = availableCoreNum;
#ifdef LOCAL_CAP_AIV
    if (maxCores > static_cast<int64_t>(LOCAL_CAP_AIV)) maxCores = static_cast<int64_t>(LOCAL_CAP_AIV);
#endif
    if (maxCores < 1) maxCores = 1;
    const int32_t dtype = info_d.tensors[0].dtype;
    const int64_t elemBytes = (dtype == 1) ? 2 : 4;
    const double spanD = static_cast<double>(r_c) - static_cast<double>(r_min);
    constexpr double kPiD = 3.14159265358979323846;
    const double scaleD = std::sqrt(2.0 / spanD) * kPiD / spanD;
    const double spD = (p > 0) ? std::pow(scaleD, 1.0 / static_cast<double>(p)) : 1.0;
    const RbfHostParams params{
        totalSlots, N_b, p, dtype, elemBytes, N_b * elemBytes, maxCores, r_c, r_min, spanD, scaleD,
        static_cast<float>(-spD / static_cast<double>(r_c)), static_cast<float>(1.0 / spanD)
    };
    if (TryLaunchRbfStream(d, idx, rbf, stream, params)) return;
    if (TryLaunchRbfTinyF32(d, idx, rbf, stream, params)) return;
    if (TryLaunchRbfNb16(d, idx, rbf, stream, params)) return;
    LaunchRbfGeneral(d, idx, rbf, stream, params);
}
#else
#include "rbf_common.h"
#include "regime_general.h"
#endif  // RBF_OPP_BUILD
