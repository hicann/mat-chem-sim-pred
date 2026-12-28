/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_host.h"

#include <cstring>
#include <new>

extern "C" aclError aclrtlaunch_patch_embed_overlap_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void *x,
    void *z,
    void *padMask,
    void *tilingGm);

namespace qiji_pe_host {

namespace {

struct PeShapeMetrics {
    int64_t rows;
    int64_t seqLen;
    int64_t patchLen;
    int64_t stride;
    int64_t numP;
    int64_t rowOut;
    int64_t zWords;
    int64_t mBytes;
    int64_t zBytes;
    int64_t ioBytes;
    int32_t padMode;
};

int64_t PeGcdPositive(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return (a > 0) ? a : 1;
}

uint64_t PePackGeom(int64_t l, int64_t p, int64_t d, int64_t s)
{
    return static_cast<uint64_t>(s & 0xFFFFLL) |
        (static_cast<uint64_t>(d & 0xFFFFLL) << 16) |
        (static_cast<uint64_t>(p & 0xFFFFLL) << 32) |
        (static_cast<uint64_t>(l & 0xFFFFLL) << 48);
}

void PeBuildPhaseMask(int64_t d, int64_t period, int64_t cnt, uint64_t &lo, uint64_t &hi)
{
    __uint128_t acc = 0;
    __uint128_t md = (d >= 128) ? ~static_cast<__uint128_t>(0)
                                : ((static_cast<__uint128_t>(1) << d) - 1);
    for (int64_t k = 0; k < cnt; ++k) {
        int64_t bit = k * period;
        if (bit < 128) {
            acc |= (md << bit);
        }
    }
    lo = static_cast<uint64_t>(acc);
    hi = static_cast<uint64_t>(acc >> 64);
}

bool ParsePePadMode(const char *pad, int32_t &padMode)
{
    if (pad == nullptr) {
        return false;
    }
    if (std::strcmp(pad, "zero") == 0) {
        padMode = 0;
        return true;
    }
    if (std::strcmp(pad, "last") == 0) {
        padMode = 1;
        return true;
    }
    return false;
}

void InitPeTilingBase(const PeShapeMetrics &m, PeDispatchTiling &out)
{
    out.routeId = PE_ROUTE_FALLBACK;
    out.blockDim = 1u;
    out.rows = m.rows;
    out.seqLen = m.seqLen;
    out.patchLen = m.patchLen;
    out.stride = m.stride;
    out.numP = m.numP;
    out.padMode = m.padMode;
    out.reserved = 0;
    out.geom = 0ULL;
    out.cfg = 0ULL;
    out.bmLo = 0ULL;
    out.bmHi = 0ULL;
    out.pLd = 0ULL;
    out.pCtrl = 0ULL;
    out.sched = 0ULL;
}

bool ComputePeMetrics(
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, int32_t padMode, PeShapeMetrics &m)
{
    if (batch <= 0 || channels <= 0 || seqLen <= 0) {
        return false;
    }
    if (patchLen <= 0 || stride <= 0) {
        return false;
    }
    int64_t rows = 0;
    if (__builtin_mul_overflow(batch, channels, &rows)) {
        return false;
    }
    m.rows = rows;
    m.seqLen = seqLen;
    m.patchLen = patchLen;
    m.stride = stride;
    m.padMode = padMode;
    if (seqLen < patchLen) {
        m.numP = 1;
        m.rowOut = patchLen;
    } else {
        if (stride == 0) {
            return false;
        }
        m.numP = (seqLen - patchLen) / stride + 1;
        if (__builtin_mul_overflow(m.numP, patchLen, &m.rowOut)) {
            return false;
        }
    }
    int64_t ioWords = 0;
    int64_t ioDataBytes = 0;
    if (__builtin_mul_overflow(rows, m.rowOut, &m.zWords) ||
        __builtin_mul_overflow(rows, m.numP, &m.mBytes) ||
        __builtin_mul_overflow(m.zWords, static_cast<int64_t>(4), &m.zBytes)) {
        return false;
    }
    if (__builtin_mul_overflow(rows, seqLen + m.rowOut, &ioWords) ||
        __builtin_mul_overflow(ioWords, static_cast<int64_t>(4), &ioDataBytes)) {
        return false;
    }
    m.ioBytes = ioDataBytes + m.mBytes;
    return true;
}

void PlanPeShortPad(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    if (m.rows == 1 && m.patchLen <= 64) {
        out.routeId = PE_ROUTE_PAD_TINY;
        out.blockDim = 1u;
        out.cfg = static_cast<uint64_t>(m.padMode & 1) |
            (static_cast<uint64_t>(m.seqLen & 0xFFFFLL) << 4) |
            (static_cast<uint64_t>(m.patchLen & 0xFFFFLL) << 20);
        return;
    }
    int64_t w = (m.rows < dieAiv) ? m.rows : dieAiv;
    if (w < 1) {
        w = 1;
    }
    out.routeId = PE_ROUTE_FALLBACK;
    out.blockDim = static_cast<uint32_t>(w);
    out.bmLo = static_cast<uint64_t>(m.rows);
    out.pLd = static_cast<uint64_t>(static_cast<uint32_t>(m.seqLen)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(m.patchLen)) << 32);
    out.pCtrl = 1ULL |
        (static_cast<uint64_t>(m.stride & 0xFFFFFFLL) << 24) |
        (static_cast<uint64_t>(w & 0xFFFLL) << 48) |
        (1ULL << 60) |
        (static_cast<uint64_t>(m.padMode & 1) << 62);
    out.sched = static_cast<uint64_t>(m.rows / w) |
        (static_cast<uint64_t>(m.rows % w) << 32);
}

bool TryPlanPeCopy(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    if (m.patchLen == 0 || m.stride != m.patchLen || (m.seqLen % m.patchLen) != 0) {
        return false;
    }
    int64_t blk32 = m.zWords >> 3;
    bool aligned = ((m.zWords & 7) == 0) && (m.mBytes > 0) && (m.mBytes <= 256);
    if (aligned && m.zWords <= 2048) {
        out.routeId = PE_ROUTE_COPY_TINY;
        out.blockDim = 1u;
        out.cfg = static_cast<uint64_t>(blk32 & 0xFFFFLL) |
            (static_cast<uint64_t>(m.mBytes & 0xFFFFLL) << 16);
        return true;
    }
    if (aligned && m.zWords <= 16384 && dieAiv >= 4 && blk32 >= 16) {
        int64_t w = 4;
        out.routeId = PE_ROUTE_COPY_QUAD4;
        out.blockDim = 4u;
        out.cfg = static_cast<uint64_t>(w & 0xFFLL) |
            (static_cast<uint64_t>((blk32 / w) & 0xFFFFLL) << 8) |
            (static_cast<uint64_t>((blk32 % w) & 0xFFLL) << 24) |
            (static_cast<uint64_t>(m.mBytes & 0xFFFFLL) << 32);
        return true;
    }
    int64_t w = dieAiv;
    if (blk32 > 0 && w > blk32) {
        w = blk32;
    }
    if (w < 1) {
        w = 1;
    }
    out.routeId = PE_ROUTE_FALLBACK;
    out.blockDim = static_cast<uint32_t>(w);
    out.bmLo = static_cast<uint64_t>(m.zWords);
    out.pLd = static_cast<uint64_t>(m.mBytes);
    out.pCtrl = (static_cast<uint64_t>(w & 0xFFFLL) << 48) | (2ULL << 60);
    out.sched = static_cast<uint64_t>((blk32 / w) & 0xFFFFFFFFLL) |
        (static_cast<uint64_t>((blk32 % w) & 0xFFFFFFFFLL) << 32);
    return true;
}

bool TryPlanPeBal2w(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    int64_t w1d = dieAiv;
    if (w1d <= 0 || m.ioBytes > 8388608LL || m.rows >= w1d * 4) {
        return false;
    }
    if (m.numP < 16 || m.mBytes > 0xFFFFFFFLL) {
        return false;
    }
    int64_t g = PeGcdPositive(m.patchLen * 4, 512);
    if (g == 0 || g < 0) {
        return false;
    }
    int64_t pUnit = (g == 0) ? 0 : (512 / g);
    if (pUnit <= 0 || pUnit > 4095 || (m.mBytes % pUnit) != 0) {
        return false;
    }
    int64_t totU = m.mBytes / pUnit;
    if (totU < w1d * 2) {
        return false;
    }
    int64_t maxU = (totU + w1d - 1) / w1d;
    int64_t waveP = ((maxU + 1) >> 1) * pUnit;
    int64_t inNeed = waveP * m.stride + 4 * m.patchLen + 32;
    int64_t outNeed = waveP * m.patchLen;
    if (waveP > 2 * m.numP || waveP > 2040 || inNeed > 4096 || outNeed > 8192) {
        return false;
    }
    int64_t baseU = totU / w1d;
    int64_t remU = totU % w1d;
    uint32_t recip = static_cast<uint32_t>((1ULL << 32) / static_cast<uint64_t>(m.numP)) + 1u;
    out.routeId = PE_ROUTE_BAL2W;
    out.blockDim = static_cast<uint32_t>(w1d);
    out.geom = PePackGeom(m.seqLen, m.numP, m.patchLen, m.stride);
    out.sched = static_cast<uint64_t>(w1d & 0xFFLL) |
        (static_cast<uint64_t>(pUnit & 0xFFFLL) << 8) |
        (static_cast<uint64_t>(remU & 0xFFFLL) << 20) |
        (static_cast<uint64_t>(baseU & 0xFFFFFLL) << 32);
    out.cfg = static_cast<uint64_t>(m.mBytes & 0xFFFFFFFFLL) |
        (static_cast<uint64_t>(recip) << 32);
    return true;
}

int64_t FindPeRingTg(const PeShapeMetrics &m, int64_t w, int64_t ns)
{
    int64_t denIn = ns * m.seqLen;
    int64_t denOut = ns * m.rowOut;
    if (denIn <= 0 || denOut <= 0) {
        return 0;
    }
    int64_t tg = (ns == 4 && m.rows >= w * 16) ? 8 : 255;
    int64_t gIn = 48000 / denIn;
    int64_t gOut = 48000 / denOut;
    if (gIn < tg) {
        tg = gIn;
    }
    if (gOut < tg) {
        tg = gOut;
    }
    while (tg >= 1) {
        int64_t os = (((tg * m.rowOut * 4) + 31) & ~31LL) + 64;
        int64_t is = (((tg * m.seqLen * 4) + 31) & ~31LL) + 64;
        int64_t totUb = (((ns * os) + 63) & ~63LL) + ns * is;
        if (totUb <= 195584 && os >= 128) {
            return tg;
        }
        --tg;
    }
    return 0;
}

bool TryPlanPeRing(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    if (dieAiv <= 0 || (m.seqLen >> 3) > 255 || (m.rowOut >> 3) > 255) {
        return false;
    }
    int64_t w = dieAiv;
    int64_t selNs = 0;
    int64_t selG = 0;
    int64_t selAh = 1;
    for (int64_t ns = 4; ns >= 2; ns -= 2) {
        int64_t tg = FindPeRingTg(m, w, ns);
        if (tg >= 1) {
            int64_t wtg = w * tg;
            if (wtg <= 0) {
                continue;
            }
            int64_t fw = m.rows / wtg;
            int64_t rem = m.rows - fw * wtg;
            if (fw <= 0xFFFFFLL && (rem / w) <= 255) {
                selNs = ns;
                selG = tg;
                selAh = (ns == 4) ? 3 : 1;
                break;
            }
        }
    }
    if (selNs < 2 || selG < 1) {
        return false;
    }
    int64_t fw = m.rows / (w * selG);
    int64_t rem = m.rows - fw * w * selG;
    out.routeId = PE_ROUTE_RING_CYC;
    out.blockDim = static_cast<uint32_t>(w);
    out.geom = PePackGeom(m.seqLen, m.numP, m.patchLen, m.stride);
    out.cfg = static_cast<uint64_t>(w & 0xFFLL) |
        (static_cast<uint64_t>(selG & 0xFFFLL) << 8) |
        (static_cast<uint64_t>(selNs & 0xFLL) << 20) |
        (static_cast<uint64_t>(selAh & 0xFLL) << 24) |
        (static_cast<uint64_t>(fw & 0xFFFFFLL) << 28) |
        (static_cast<uint64_t>((rem / w) & 0xFFLL) << 48) |
        (static_cast<uint64_t>((rem % w) & 0xFFLL) << 56);
    return true;
}

bool TryPlanPeAligned8(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    if (((m.seqLen | m.patchLen | m.stride) & 7) != 0) {
        return false;
    }
    if ((m.patchLen >> 3) > 31 || (m.stride >> 3) > 31) {
        return false;
    }
    if (m.seqLen > 8192 || m.rowOut > 16384) {
        return false;
    }
    if (TryPlanPeBal2w(m, dieAiv, out)) {
        return true;
    }
    return TryPlanPeRing(m, dieAiv, out);
}

bool TryPlanPeGather(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    if (m.rows > 4095 || m.mBytes > 256 || m.zBytes > 12288) {
        return false;
    }
    if (m.seqLen > 8191 || m.numP > 8191 || m.patchLen > 1023 || m.stride > 1023) {
        return false;
    }
    if ((m.patchLen & 1) != 0) {
        return false;
    }
    uint64_t desc = static_cast<uint64_t>(m.stride & 0x3FFLL) |
        (static_cast<uint64_t>(m.patchLen & 0x3FFLL) << 10) |
        (static_cast<uint64_t>(m.numP & 0x1FFFLL) << 20) |
        (static_cast<uint64_t>(m.seqLen & 0x1FFFLL) << 33) |
        (static_cast<uint64_t>(m.rows & 0xFFFLL) << 46);
    if (m.zWords <= 64 && m.rows * m.seqLen <= 1024) {
        out.routeId = PE_ROUTE_GATHER_MICRO;
        out.blockDim = 1u;
        out.cfg = desc;
        return true;
    }
    int64_t halfR = (m.rows + 1) >> 1;
    if (dieAiv >= 2 && (m.rowOut & 7) == 0 && halfR * m.seqLen <= 4096 && halfR * m.rowOut <= 4096) {
        out.routeId = PE_ROUTE_GATHER_SMALL;
        out.blockDim = 2u;
        out.cfg = desc;
        return true;
    }
    return false;
}

struct PePhasePlan {
    int64_t nPh;
    int64_t pPh;
    int64_t w;
    int64_t rCh;
};

bool CheckPePhaseEligibility(const PeShapeMetrics &m, int64_t &nPh)
{
    if ((m.patchLen & 7) != 0 || m.stride >= m.patchLen || m.seqLen > 128) {
        return false;
    }
    if (m.rows > 0xFFFFFFLL || m.mBytes > 0xFFFFFFFFLL || m.stride <= 0) {
        return false;
    }
    nPh = (m.patchLen + m.stride - 1) / m.stride;
    int64_t dBlk = m.patchLen >> 3;
    if (nPh < 2 || nPh > 3 || (m.numP % nPh) != 0) {
        return false;
    }
    return (nPh * dBlk) <= 31 && m.stride * (nPh - 1) < 64;
}

bool ComputePePhasePlan(const PeShapeMetrics &m, int64_t dieAiv, PePhasePlan &plan)
{
    int64_t nPh = 0;
    if (!CheckPePhaseEligibility(m, nPh)) {
        return false;
    }
    int64_t w = (m.ioBytes <= 524288LL && dieAiv >= 10) ? 10 : dieAiv;
    if (w <= 0) {
        return false;
    }
    plan.nPh = nPh;
    plan.pPh = m.numP / nPh;
    plan.w = w;
    int64_t g = PeGcdPositive(m.rowOut * 4, 512);
    int64_t rAlign = (g > 0) ? (512 / g) : 1;
    int64_t rawCh = (m.rows + w - 1) / w;
    plan.rCh = rawCh;
    if (rAlign > 0 && rAlign <= 64) {
        int64_t al = ((rawCh + rAlign - 1) / rAlign) * rAlign;
        if (al <= rawCh + rAlign) {
            plan.rCh = al;
        }
    }
    return plan.rCh > 0 && plan.pPh <= 255 && plan.rCh <= 32767;
}

bool TryPlanPePhaseVred(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    PePhasePlan plan{};
    if (!ComputePePhasePlan(m, dieAiv, plan)) {
        return false;
    }
    int64_t r0Max = (plan.rCh + 1) >> 1;
    if (r0Max * m.seqLen > 6144 || r0Max * plan.pPh * m.patchLen > 5120) {
        return false;
    }
    if (r0Max * m.rowOut > 8192 || (r0Max * plan.pPh) > 2040) {
        return false;
    }
    int64_t actW = (m.rows + plan.rCh - 1) / plan.rCh;
    int64_t w = (actW < plan.w) ? actW : plan.w;
    int64_t lastR = m.rows - (w - 1) * plan.rCh;
    int64_t tailM = (w >= 2 && (plan.rCh - lastR) >= 2 && m.mBytes <= 13312) ? 1 : 0;
    uint64_t bmLo = 0ULL;
    uint64_t bmHi = 0ULL;
    PeBuildPhaseMask(m.patchLen, plan.nPh * m.stride, plan.pPh, bmLo, bmHi);
    out.routeId = PE_ROUTE_PHASE_VRED;
    out.blockDim = static_cast<uint32_t>(w);
    out.geom = PePackGeom(m.seqLen, m.numP, m.patchLen, m.stride);
    out.bmLo = bmLo;
    out.bmHi = bmHi;
    out.cfg = static_cast<uint64_t>(tailM & 1LL) |
        (static_cast<uint64_t>(w & 0x7FLL) << 1) |
        (static_cast<uint64_t>(m.rows & 0xFFFFFFLL) << 8) |
        (static_cast<uint64_t>(plan.rCh & 0x7FFFLL) << 32) |
        (static_cast<uint64_t>(plan.pPh & 0xFFLL) << 47) |
        (static_cast<uint64_t>(plan.nPh & 0x3LL) << 55);
    return true;
}

void PlanPeFallback(const PeShapeMetrics &m, int64_t dieAiv, PeDispatchTiling &out)
{
    int64_t w = (m.rows < dieAiv) ? m.rows : dieAiv;
    if (w < 1) {
        w = 1;
    }
    out.routeId = PE_ROUTE_FALLBACK;
    out.blockDim = static_cast<uint32_t>(w);
    out.bmLo = static_cast<uint64_t>(m.rows);
    out.pLd = static_cast<uint64_t>(static_cast<uint32_t>(m.seqLen)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(m.patchLen)) << 32);
    out.pCtrl = static_cast<uint64_t>(m.numP & 0xFFFFFFLL) |
        (static_cast<uint64_t>(m.stride & 0xFFFFFFLL) << 24) |
        (static_cast<uint64_t>(w & 0xFFFLL) << 48);
    out.sched = static_cast<uint64_t>(m.rows / w) |
        (static_cast<uint64_t>(m.rows % w) << 32);
}

bool ValidateOutputShapes(const PeTensorDesc *x, const PeTensorDesc *z,
                          const PeTensorDesc *padMask, const PeDispatchTiling &t)
{
    if (z->numDims != 4 || padMask->numDims != 3) {
        return false;
    }
    if (z->dims[0] != x->dims[0] || z->dims[1] != x->dims[1] ||
        z->dims[2] != t.numP || z->dims[3] != t.patchLen) {
        return false;
    }
    if (padMask->dims[0] != x->dims[0] || padMask->dims[1] != x->dims[1] ||
        padMask->dims[2] != t.numP) {
        return false;
    }
    return true;
}

}

aclError ComputePeDispatchTiling(
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, const char *pad,
    int64_t coreNum, PeDispatchTiling &out)
{
    int32_t padMode = 0;
    if (!ParsePePadMode(pad, padMode)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    PeShapeMetrics m{};
    if (!ComputePeMetrics(batch, channels, seqLen, patchLen, stride, padMode, m)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    InitPeTilingBase(m, out);
    int64_t dieAiv = (coreNum > 20) ? 20 : ((coreNum > 0) ? coreNum : 1);
    if (seqLen < patchLen) {
        PlanPeShortPad(m, dieAiv, out);
        return ACL_SUCCESS;
    }
    if (TryPlanPeCopy(m, dieAiv, out)) {
        return ACL_SUCCESS;
    }
    if (TryPlanPeAligned8(m, dieAiv, out)) {
        return ACL_SUCCESS;
    }
    if (TryPlanPeGather(m, dieAiv, out)) {
        return ACL_SUCCESS;
    }
    if (TryPlanPePhaseVred(m, dieAiv, out)) {
        return ACL_SUCCESS;
    }
    PlanPeFallback(m, dieAiv, out);
    return ACL_SUCCESS;
}

}

aclError aclnnPatchEmbedOverlapGetWorkspaceSize(
    const qiji_pe_host::PeTensorDesc *x,
    int64_t patchLen,
    int64_t stride,
    const char *pad,
    qiji_pe_host::PeTensorDesc *z,
    qiji_pe_host::PeTensorDesc *padMask,
    uint64_t *workspaceSize,
    qiji_pe_host::PeExecutor **executor)
{
    if (x == nullptr || z == nullptr || padMask == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize == nullptr || executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (x->data == nullptr || z->data == nullptr || padMask->data == nullptr || x->numDims != 3) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t coreNum = 20;
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS) {
        int64_t devCores = 0;
        if (aclrtGetDeviceInfo(devId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &devCores) == ACL_SUCCESS && devCores > 0) {
            coreNum = devCores;
        }
    }
    qiji_pe_host::PeDispatchTiling tiling{};
    aclError ret = qiji_pe_host::ComputePeDispatchTiling(
        x->dims[0], x->dims[1], x->dims[2], patchLen, stride, pad, coreNum, tiling);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    if (!qiji_pe_host::ValidateOutputShapes(x, z, padMask, tiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    qiji_pe_host::PeExecutor *exec = new (std::nothrow) qiji_pe_host::PeExecutor();
    if (exec == nullptr) {
        return ACL_ERROR_BAD_ALLOC;
    }
    exec->x = *x;
    exec->z = *z;
    exec->padMask = *padMask;
    exec->tiling = tiling;
    *workspaceSize = ((sizeof(qiji_pe_host::PeDispatchTiling) + 63u) & ~static_cast<uint64_t>(63u));
    *executor = exec;
    return ACL_SUCCESS;
}

aclError aclnnPatchEmbedOverlap(
    void *workspace,
    uint64_t workspaceSize,
    qiji_pe_host::PeExecutor *executor,
    aclrtStream stream)
{
    if (executor == nullptr || workspace == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize < sizeof(qiji_pe_host::PeDispatchTiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError ret = aclrtMemcpyAsync(
        workspace,
        workspaceSize,
        &executor->tiling,
        sizeof(qiji_pe_host::PeDispatchTiling),
        ACL_MEMCPY_HOST_TO_DEVICE,
        stream);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    return aclrtlaunch_patch_embed_overlap_kernel(
        executor->tiling.blockDim,
        stream,
        executor->x.data,
        executor->z.data,
        executor->padMask.data,
        workspace);
}

void aclnnPatchEmbedOverlapDestroyExecutor(qiji_pe_host::PeExecutor *executor)
{
    delete executor;
}
