/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"

#include <cmath>
#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_rb_t1_nb1_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_t1_nb1_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_t1_nb2_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d, float lim1);
uint32_t aclrtlaunch_rb_t1_nb2_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d, float lim1);
uint32_t aclrtlaunch_rb_t1_nb8_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_t1_nb8_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_t1_nb16_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_t1_nb16_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);

uint32_t aclrtlaunch_rb_mc64_nb8_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc64_nb8_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc64_nb16_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc64_nb16_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc512_nb16_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc512_nb16_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float invH2, float es, float neg4d);
uint32_t aclrtlaunch_rb_mc64_f16_nb16_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float ho, float ea, float eb);
uint32_t aclrtlaunch_rb_mc64_f16_nb16_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float ho, float ea, float eb);
uint32_t aclrtlaunch_rb_mc64_f32_gen(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint32_t meta, float rc, float rmin, float invH2, float es, float neg4d);

uint32_t aclrtlaunch_rb_tiny_f32_gen(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb);
uint32_t aclrtlaunch_rb_tiny_f16_gen(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb);

uint32_t aclrtlaunch_rb_stream_nb8_al(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float invH2,
    float negLamInvRc, float lam0, float neg4d);
uint32_t aclrtlaunch_rb_stream_nb8_gn(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float invH2,
    float negLamInvRc, float lam0, float neg4d);
uint32_t aclrtlaunch_rb_stream_f32_vec(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb);
uint32_t aclrtlaunch_rb_stream_f16_vec(
    uint32_t blockDim, aclrtStream stream, void* d, void* idx, void* out,
    uint64_t p0, uint32_t bu, float rc, float rmin, float ho, float ea, float eb);
}

namespace {

constexpr double kPiF64 = 3.14159265358979323846;
constexpr double kSincC4D = 2.6089881976e-06;
constexpr double kCosC4D = 2.3194991401e-05;
constexpr uint64_t kMaxRows = 64000000ULL;
constexpr uint64_t kMaxOutElems = 268435456ULL;
constexpr uint32_t kUnitRows = 64U;

struct RbbParams {
    uint64_t rows;
    uint64_t outBytes;
    bool isFp16;
    uint32_t nb;
    int64_t pOrder;
    uint32_t avail;
    uint32_t singleWave;
    float rcUse;
    float rminUse;
    float invRc;
    float halfOmega;
    float invH2;
    float envScaleD;
    float neg4d;
    double normOmega64;
    double scale64;
    double scaleD64;
    double rc64;
    bool allAlignedF32;
    bool allAlignedF16;
};

inline int64_t DoubleToI64Bits(double x)
{
    union {
        double d;
        int64_t i;
    } cvt;
    cvt.d = x;
    return cvt.i;
}

inline double I64BitsToDouble(int64_t i)
{
    union {
        double d;
        int64_t i;
    } cvt;
    cvt.i = i;
    return cvt.d;
}

inline uint32_t FloatToU32Bits(float x)
{
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = x;
    return cvt.u;
}

inline float U32BitsToFloat(uint32_t u)
{
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.u = u;
    return cvt.f;
}

inline double HostRoot5(double x)
{
    const int64_t ix = DoubleToI64Bits(x);
    constexpr int64_t kBias = 0x3FF0000000000000LL;
    const int64_t iy = kBias + (ix - kBias) / 5LL;
    double y = I64BitsToDouble(iy);
    for (int k = 0; k < 4; ++k) {
        const double y2 = y * y;
        y = 0.2 * (4.0 * y + x / (y2 * y2));
    }
    return y;
}

inline float HostRoundToF16(float x)
{
    const uint32_t bits = FloatToU32Bits(x);
    const uint32_t sign = bits & 0x80000000U;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    const uint32_t mant = bits & 0x7FFFFFU;
    if (exp == 128) {
        return x;
    }
    if (exp > 15) {
        return U32BitsToFloat(sign | 0x7F800000U);
    }
    if (exp >= -14) {
        uint32_t hMant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (hMant & 1U))) {
            ++hMant;
            if (hMant == 0x400U) {
                hMant = 0U;
                ++exp;
            }
        }
        const uint32_t outBits = sign | (static_cast<uint32_t>(exp + 127) << 23) | (hMant << 13);
        return U32BitsToFloat(outBits);
    }
    return 0.0f;
}

inline int64_t QueryL2BytesCached()
{
    static int64_t cached = 0;
    if (cached > 0) {
        return cached;
    }
    int32_t dev = 0;
    int64_t l2 = 0;
    if (aclrtGetDevice(&dev) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_L2_CACHE_SIZE, &l2) == ACL_SUCCESS &&
        l2 > 0) {
        cached = l2;
        return cached;
    }
    cached = 100663296LL;
    return cached;
}

inline int32_t ToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline bool ValidateRbbBasic(
    const void* d, const void* idx, const void* rbf, const void* stream,
    int64_t availableCoreNum, aclDataType dtype, int64_t numBasis, int64_t pOrder)
{
    if (!d || !idx || !rbf || !stream || availableCoreNum <= 0) {
        return false;
    }
    if ((dtype != ACL_FLOAT && dtype != ACL_FLOAT16) ||
        numBasis < 1 || numBasis > 16 || (pOrder != 4 && pOrder != 5)) {
        return false;
    }
    return true;
}

inline bool ValidateRbbRadii(float rC, float rMin)
{
    if (!std::isfinite(rC) || !std::isfinite(rMin)) {
        return false;
    }
    return (rC >= 3.0f && rC <= 8.0f && rMin >= 0.5f && rMin <= 2.0f && rC - rMin >= 1.0f);
}

inline bool ComputeValidatedRows(
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors, int64_t numBasis, uint64_t& rows)
{
    if (batchSize <= 0 || numAtoms <= 0 || numNeighbors <= 0 || numNeighbors > 128) {
        return false;
    }
    const uint64_t bU64 = static_cast<uint64_t>(batchSize);
    const uint64_t nU64 = static_cast<uint64_t>(numAtoms);
    const uint64_t kU64 = static_cast<uint64_t>(numNeighbors);
    if (bU64 > kMaxRows / nU64) {
        return false;
    }
    const uint64_t bn = bU64 * nU64;
    if (bn > kMaxRows / kU64) {
        return false;
    }
    rows = bn * kU64;
    return (rows <= kMaxRows && rows * static_cast<uint64_t>(numBasis) <= kMaxOutElems);
}

inline RbbParams BuildRbbParams(
    const void* d, const void* idx, const void* rbf, uint64_t rows,
    aclDataType dtype, float rC, float rMin, int64_t numBasis, int64_t pOrder,
    int64_t availableCoreNum)
{
    RbbParams p{};
    p.rows = rows;
    p.isFp16 = (dtype == ACL_FLOAT16);
    p.nb = static_cast<uint32_t>(numBasis);
    p.pOrder = pOrder;
    const uint32_t elemBytes = p.isFp16 ? 2U : 4U;
    p.outBytes = rows * static_cast<uint64_t>(p.nb) * static_cast<uint64_t>(elemBytes);
    p.avail = static_cast<uint32_t>(availableCoreNum > 255 ? 255 : availableCoreNum);
    p.singleWave = (p.avail >= 2U) ? (p.avail >> 1) : 1U;

    const double span64 = static_cast<double>(rC) - static_cast<double>(rMin);
    const double omega64 = kPiF64 / span64;
    const double norm64 = std::sqrt(2.0 / span64);
    const double halfOmega64 = 0.5 * omega64;
    p.normOmega64 = norm64 * omega64;
    p.rcUse = p.isFp16 ? HostRoundToF16(rC) : rC;
    p.rminUse = p.isFp16 ? HostRoundToF16(rMin) : rMin;
    p.rc64 = static_cast<double>(p.rcUse);
    p.invRc = static_cast<float>(1.0 / p.rc64);
    p.halfOmega = static_cast<float>(halfOmega64);

    const double h2 = halfOmega64 * halfOmega64;
    const double h4 = h2 * h2;
    const double h8 = h4 * h4;
    const double h16 = h8 * h8;
    p.scale64 = p.normOmega64 * kSincC4D * kCosC4D;
    p.scaleD64 = p.scale64 * h16;
    const double rc2 = p.rc64 * p.rc64;
    const double rc4 = rc2 * rc2;
    const double invRcP = (pOrder == 5) ? (-1.0 / (rc4 * p.rc64)) : (1.0 / rc4);
    p.invH2 = static_cast<float>(1.0 / h2);
    p.envScaleD = static_cast<float>(p.scaleD64 * invRcP);
    p.neg4d = static_cast<float>(-4.0 * kSincC4D * kSincC4D * (h16 * h2));

    const bool ptrAligned32 =
        ((reinterpret_cast<uint64_t>(d) | reinterpret_cast<uint64_t>(idx) |
          reinterpret_cast<uint64_t>(rbf)) & 31ULL) == 0ULL;
    p.allAlignedF32 = ptrAligned32 && ((rows & 7ULL) == 0ULL);
    p.allAlignedF16 = ptrAligned32 && ((rows & 15ULL) == 0ULL);
    return p;
}

inline bool TryLaunchTiny64F32(
    void* d, void* idx, void* rbf, aclrtStream aclStream, const RbbParams& p, int32_t& status)
{
    if (p.isFp16 || p.rows > 64ULL) {
        return false;
    }
    const uint32_t meta = static_cast<uint32_t>(p.rows) | (p.nb << 24) | ((p.pOrder == 5) ? (1U << 29) : 0U);
    if (p.nb == 2U) {
        const double uMin = 1.0 - static_cast<double>(p.rminUse) / p.rc64;
        const double uMin2 = uMin * uMin;
        const double envMin64 = (p.pOrder == 5) ? (uMin2 * uMin2 * uMin) : (uMin2 * uMin2);
        const float lim1 = static_cast<float>(p.normOmega64 * envMin64);
        status = ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_t1_nb2_al(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d, lim1)
            : aclrtlaunch_rb_t1_nb2_gn(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d, lim1));
        return true;
    }
    if (p.nb == 8U) {
        status = ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_t1_nb8_al(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_t1_nb8_gn(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
        return true;
    }
    if (p.nb == 16U) {
        status = ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_t1_nb16_al(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_t1_nb16_gn(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
        return true;
    }
    if (p.nb == 1U) {
        status = ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_t1_nb1_al(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_t1_nb1_gn(1U, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
        return true;
    }
    return false;
}

inline uint32_t SelectTargetCores(
    uint64_t outBytes, uint64_t totalUnits, uint32_t avail, uint32_t singleWave)
{
    uint32_t targetCores = 1U;
    if (outBytes <= 4096ULL) {
        targetCores = 1U;
    } else if (outBytes <= 32768ULL) {
        targetCores = (totalUnits <= static_cast<uint64_t>(singleWave))
            ? static_cast<uint32_t>(totalUnits) : singleWave;
    } else if (outBytes <= 131072ULL) {
        uint32_t want = static_cast<uint32_t>(outBytes >> 14);
        if (want < 4U) want = 4U;
        if (want > singleWave) want = singleWave;
        if (static_cast<uint64_t>(want) > totalUnits) want = static_cast<uint32_t>(totalUnits);
        targetCores = want;
    } else if (outBytes < 4194304ULL) {
        targetCores = singleWave;
    } else {
        targetCores = avail;
    }
    if (static_cast<uint64_t>(targetCores) > totalUnits) {
        targetCores = static_cast<uint32_t>(totalUnits);
    }
    return (targetCores == 0U) ? 1U : targetCores;
}

inline int32_t LaunchMc64(
    void* d, void* idx, void* rbf, aclrtStream aclStream, const RbbParams& p, uint32_t targetCores)
{
    const uint32_t meta = static_cast<uint32_t>(p.rows) | (p.nb << 24) | ((p.pOrder == 5) ? (1U << 29) : 0U);
    if (p.isFp16) {
        const float f16Scale = static_cast<float>(p.scale64);
        return ToAclStatus(p.allAlignedF16
            ? aclrtlaunch_rb_mc64_f16_nb16_al(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.halfOmega, p.invRc, f16Scale)
            : aclrtlaunch_rb_mc64_f16_nb16_gn(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.halfOmega, p.invRc, f16Scale));
    }
    if (p.nb == 8U) {
        return ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_mc64_nb8_al(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_mc64_nb8_gn(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
    }
    if (p.nb == 16U) {
        return ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_mc64_nb16_al(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_mc64_nb16_gn(targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
    }
    return ToAclStatus(aclrtlaunch_rb_mc64_f32_gen(
        targetCores, aclStream, d, idx, rbf, meta, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
}

inline uint64_t ComputePackedMetaP0(
    const RbbParams& p, uint32_t targetCores, uint32_t extraCores)
{
    const uint64_t l2Bytes = static_cast<uint64_t>(QueryL2BytesCached());
    uint32_t cacheMode = 0U;
    if (p.outBytes >= ((l2Bytes * 7ULL) >> 3)) {
        cacheMode = 1U;
    } else if (p.outBytes >= 4194304ULL) {
        cacheMode = 2U;
    }
    return p.rows |
           (static_cast<uint64_t>(p.nb) << 32) |
           ((p.pOrder == 5) ? (1ULL << 37) : 0ULL) |
           (static_cast<uint64_t>(cacheMode) << 38) |
           (static_cast<uint64_t>(targetCores) << 40) |
           (static_cast<uint64_t>(extraCores) << 48);
}

inline int32_t LaunchMultiCoreStream(
    void* d, void* idx, void* rbf, aclrtStream aclStream, const RbbParams& p,
    uint32_t targetCores, uint32_t baseUnits, uint32_t extraCores, uint64_t maxMyRows)
{
    const uint64_t p0 = ComputePackedMetaP0(p, targetCores, extraCores);
    if (!p.isFp16 && p.nb == 16U && maxMyRows <= 512ULL) {
        return ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_mc512_nb16_al(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d)
            : aclrtlaunch_rb_mc512_nb16_gn(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.invH2, p.envScaleD, p.neg4d));
    }
    if (!p.isFp16 && p.nb == 8U) {
        const double lamD64 = (p.pOrder == 5) ? HostRoot5(p.scaleD64) : std::sqrt(std::sqrt(p.scaleD64));
        const float negLamInvRcD = static_cast<float>(-lamD64 / p.rc64);
        const float lamD = static_cast<float>(lamD64);
        return ToAclStatus(p.allAlignedF32
            ? aclrtlaunch_rb_stream_nb8_al(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.invH2, negLamInvRcD, lamD, p.neg4d)
            : aclrtlaunch_rb_stream_nb8_gn(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.invH2, negLamInvRcD, lamD, p.neg4d));
    }
    const double lam64 = p.isFp16 ? 1.0 : ((p.pOrder == 5) ? HostRoot5(p.scale64) : std::sqrt(std::sqrt(p.scale64)));
    const float ea = p.isFp16 ? p.invRc : static_cast<float>(-lam64 / p.rc64);
    const float eb = p.isFp16 ? static_cast<float>(p.scale64) : static_cast<float>(lam64);
    if (maxMyRows <= 512ULL) {
        return ToAclStatus(p.isFp16
            ? aclrtlaunch_rb_tiny_f16_gen(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.halfOmega, ea, eb)
            : aclrtlaunch_rb_tiny_f32_gen(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.halfOmega, ea, eb));
    }
    return ToAclStatus(p.isFp16
        ? aclrtlaunch_rb_stream_f16_vec(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.halfOmega, ea, eb)
        : aclrtlaunch_rb_stream_f32_vec(targetCores, aclStream, d, idx, rbf, p0, baseUnits, p.rcUse, p.rminUse, p.halfOmega, ea, eb));
}

}  // namespace

extern "C" int32_t aclnnRadialBasisBatch(
    void* d, void* idx, void* rbf,
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors,
    aclDataType dtype, float rC, float rMin, int64_t numBasis, int64_t pOrder,
    int64_t availableCoreNum, void* stream)
{
    uint64_t rows = 0ULL;
    if (!ValidateRbbBasic(d, idx, rbf, stream, availableCoreNum, dtype, numBasis, pOrder) ||
        !ValidateRbbRadii(rC, rMin) ||
        !ComputeValidatedRows(batchSize, numAtoms, numNeighbors, numBasis, rows)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    auto aclStream = reinterpret_cast<aclrtStream>(stream);
    const RbbParams p = BuildRbbParams(d, idx, rbf, rows, dtype, rC, rMin, numBasis, pOrder, availableCoreNum);
    int32_t tinyStatus = ACL_SUCCESS;
    if (TryLaunchTiny64F32(d, idx, rbf, aclStream, p, tinyStatus)) {
        return tinyStatus;
    }

    const uint64_t totalUnits = (rows + kUnitRows - 1ULL) / kUnitRows;
    const uint32_t rawTargetCores = SelectTargetCores(p.outBytes, totalUnits, p.avail, p.singleWave);
    const uint32_t targetCores = rawTargetCores > 0U ? rawTargetCores : 1U;
    const uint32_t baseUnits = static_cast<uint32_t>(totalUnits / targetCores);
    const uint32_t extraCores = static_cast<uint32_t>(totalUnits % targetCores);
    uint64_t maxMyRows = (static_cast<uint64_t>(baseUnits) + (extraCores > 0U ? 1ULL : 0ULL)) * kUnitRows;
    if (maxMyRows > rows) {
        maxMyRows = rows;
    }
    if (maxMyRows <= 64ULL && (!p.isFp16 || p.nb == 16U)) {
        return LaunchMc64(d, idx, rbf, aclStream, p, targetCores);
    }
    return LaunchMultiCoreStream(d, idx, rbf, aclStream, p, targetCores, baseUnits, extraCores, maxMyRows);
}
