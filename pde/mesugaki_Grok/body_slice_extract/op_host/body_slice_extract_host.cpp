/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_host.h"
#include "body_slice_extract_tiling.h"

#include <cstdint>
#include <cstring>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_body_slice_empty(uint32_t blockDim, aclrtStream stream);
uint32_t aclrtlaunch_body_slice_tiny1_smallx_crop_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012, uint32_t xBytesFlag, uint32_t outBytes);
uint32_t aclrtlaunch_body_slice_tiny1_smallx_vgather_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012, uint32_t xBlks, uint32_t yBlks);
uint32_t aclrtlaunch_body_slice_tiny1_smallx_pad_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint32_t s0, uint32_t xBytesFlag, uint32_t padWord);
uint32_t aclrtlaunch_body_slice_tiny_smallx_pad_gen(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord);
uint32_t aclrtlaunch_body_slice_tiny1_crop_2d_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012);
uint32_t aclrtlaunch_body_slice_tiny_crop_nat32_2d_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_tiny_crop_gen(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_tiny1_largex_pad_f32(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012, uint32_t nBlksReps, uint32_t padWord);
uint32_t aclrtlaunch_body_slice_tiny_largex_pad(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord);
uint32_t aclrtlaunch_body_slice_main_m2a_full(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_main_m2a(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_main_m3_vor_planes(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_main_m3_vor_rows(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack);
uint32_t aclrtlaunch_body_slice_main_m3_bulk_unaligned(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack);
uint32_t aclrtlaunch_body_slice_main_m3_2d_planes(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work);
uint32_t aclrtlaunch_body_slice_main_pad_vor(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint32_t padWord);
uint32_t aclrtlaunch_body_slice_main_m3_2d_rows(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack);
uint32_t aclrtlaunch_body_slice_main_m3_unaligned(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack);
uint32_t aclrtlaunch_body_slice_main_gen(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* steps, void* y, MainPlan* p);
}

namespace {

struct BseHostCtx {
    void* x;
    void* starts;
    void* steps;
    void* y;
    aclrtStream stream;
    uint32_t B;
    uint32_t D0;
    uint32_t D1;
    uint32_t D2;
    uint32_t S0;
    uint32_t S1;
    uint32_t S2;
    uint32_t elemBytes;
    uint32_t flags;
    uint32_t padWord;
    uint32_t avail;
    uint32_t singleWave;
    uint32_t blockNum;
    uint64_t totalRows;
    uint64_t totalElems;
    uint64_t totalBytes;
    uint64_t xTotalBytes;
    uint64_t d012;
    uint64_t s012;
    uint64_t s012bf;
    bool isFp16;
    bool isCrop;
    bool metaAligned32;
    bool fitsPacked;
};

inline int64_t BseFetchDeviceL2Bytes()
{
    static int64_t bseCachedL2 = 0;
    if (bseCachedL2 <= 0) {
        int32_t deviceIdx = 0;
        int64_t queriedL2 = 0;
        const bool okDev = (aclrtGetDevice(&deviceIdx) == ACL_SUCCESS);
        const bool okAttr = okDev &&
            (aclrtGetDeviceInfo(deviceIdx, ACL_DEV_ATTR_L2_CACHE_SIZE, &queriedL2) == ACL_SUCCESS);
        bseCachedL2 = (okAttr && queriedL2 > 0) ? queriedL2 : 100663296LL;
    }
    return bseCachedL2;
}

inline uint16_t BseRoundMantissaHalf(uint32_t sign, uint32_t val, uint32_t rem, uint32_t halfWay)
{
    if (rem > halfWay || (rem == halfWay && (val & 1U) != 0U)) {
        ++val;
    }
    return static_cast<uint16_t>(sign | val);
}

inline uint16_t BseFloatBitsToHalf(uint32_t bits)
{
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t exp = (bits >> 23) & 255U;
    const uint32_t mant = bits & 0x7fffffU;
    if (exp == 255U) {
        const uint32_t nanBits = (mant != 0U) ? ((mant >> 13) | 0x200U) : 0U;
        return static_cast<uint16_t>(sign | 0x7c00U | nanBits);
    }
    if (exp > 142U) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }
    if (exp >= 113U) {
        const uint32_t base = ((exp - 112U) << 10) | (mant >> 13);
        return BseRoundMantissaHalf(sign, base, mant & 8191U, 4096U);
    }
    if (exp < 102U) {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t shift = 126U - exp;
    const uint32_t sig = mant | 0x800000U;
    return BseRoundMantissaHalf(sign, sig >> shift, sig & ((1U << shift) - 1U), 1U << (shift - 1U));
}

inline uint32_t BsePackPadWord(float padValue, bool isFp16)
{
    union {
        float f;
        uint32_t u;
    } conv{padValue};
    const uint32_t padBits = conv.u;
    if (!isFp16) {
        return padBits;
    }
    const uint32_t h = BseFloatBitsToHalf(padBits);
    return h | (h << 16);
}

inline int32_t BseToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline bool BseInRange(int64_t val, int64_t lo, int64_t hi)
{
    return val >= lo && val <= hi;
}

inline bool BseValidateDims(
    int64_t batch, int64_t d0, int64_t d1, int64_t d2,
    int64_t s0, int64_t s1, int64_t s2)
{
    const bool okIn = BseInRange(batch, 1, 8) && BseInRange(d0, 1, 65536) &&
                      BseInRange(d1, 1, 65536) && BseInRange(d2, 1, 65536);
    const bool okOut = BseInRange(s0, 0, 512) && BseInRange(s1, 0, 512) && BseInRange(s2, 0, 512);
    if (!okIn || !okOut || d1 <= 0 || d2 <= 0) {
        return false;
    }
    const int64_t cap = 1LL << 28;
    const int64_t safeD1 = (d1 > 0) ? d1 : 1;
    const int64_t safeD2 = (d2 > 0) ? d2 : 1;
    return (batch * d0 <= cap / safeD1) && ((batch * d0 * d1) <= cap / safeD2);
}

inline bool BseValidateMode(const char* mode)
{
    return mode == nullptr || std::strcmp(mode, "pad") == 0 || std::strcmp(mode, "crop") == 0;
}

inline bool BseComputeOutNoCache(const BseHostCtx& c)
{
    const uint64_t rowBytes64 = static_cast<uint64_t>(c.S2) * c.elemBytes;
    const uint64_t srcRowBytes64 = static_cast<uint64_t>(c.D2) * c.elemBytes;
    uint64_t rowLineBytes = (rowBytes64 + 511ULL) & ~511ULL;
    if (rowLineBytes > srcRowBytes64) {
        rowLineBytes = srcRowBytes64;
    }
    uint64_t touchedInBytes = c.totalRows * rowLineBytes;
    if (touchedInBytes > c.xTotalBytes) {
        touchedInBytes = c.xTotalBytes;
    }
    const uint64_t rwBytes = touchedInBytes + c.totalBytes;
    const int64_t l2Bytes = BseFetchDeviceL2Bytes();
    return (c.totalBytes >= 4194304ULL) && (rwBytes > (static_cast<uint64_t>(l2Bytes) * 7ULL) / 8ULL);
}

inline uint32_t BseSelectBlockNum(uint64_t totalBytes, uint32_t avail, uint32_t singleWave)
{
    uint32_t blockNum = singleWave;
    if (totalBytes <= 4096ULL) {
        blockNum = 1u;
    } else if (totalBytes <= 16384ULL) {
        blockNum = 2u;
    } else if (totalBytes <= 49152ULL) {
        blockNum = 4u;
    } else if (totalBytes >= 25165824ULL) {
        blockNum = avail;
    }
    if (blockNum > avail) {
        blockNum = avail;
    }
    uint64_t maxByL2 = totalBytes >> 9;
    if (maxByL2 == 0ULL) {
        maxByL2 = 1ULL;
    }
    if (static_cast<uint64_t>(blockNum) > maxByL2) {
        blockNum = static_cast<uint32_t>(maxByL2);
    }
    return (blockNum == 0u) ? 1u : blockNum;
}

inline void BseFinalizeCtx(BseHostCtx& c, float padValue)
{
    c.padWord = BsePackPadWord(padValue, c.isFp16);
    c.xTotalBytes = static_cast<uint64_t>(c.B) * c.D0 * c.D1 * c.D2 * c.elemBytes;
    const bool outNoCache = BseComputeOutNoCache(c);
    c.metaAligned32 = (((reinterpret_cast<uint64_t>(c.starts) | reinterpret_cast<uint64_t>(c.steps)) & 31ULL) == 0ULL);
    c.flags = (c.isCrop ? 1u : 0u) | (c.isFp16 ? 2u : 0u) |
              (outNoCache ? 4u : 0u) | (c.metaAligned32 ? 8u : 0u);
    c.singleWave = (c.avail > 20u) ? (c.avail >> 1) : c.avail;
    c.blockNum = BseSelectBlockNum(c.totalBytes, c.avail, c.singleWave);
    c.fitsPacked = (c.B <= 8u) && (c.D0 < (1u << 20)) && (c.D1 < (1u << 20)) && (c.D2 < (1u << 20)) &&
                   (c.S0 < 65536u) && (c.S1 < 65536u) && (c.S2 < 65536u) && (c.totalRows < 0xFFFFFFFFULL);
    c.d012 = static_cast<uint64_t>(c.D0) | (static_cast<uint64_t>(c.D1) << 20) | (static_cast<uint64_t>(c.D2) << 40);
    c.s012 = static_cast<uint64_t>(c.S0) | (static_cast<uint64_t>(c.S1) << 16) | (static_cast<uint64_t>(c.S2) << 32);
    c.s012bf = c.s012 | (static_cast<uint64_t>(c.B) << 48) | (static_cast<uint64_t>(c.flags) << 56);
}

inline bool BseCanTinyVgather(const BseHostCtx& c, bool xyAl32)
{
    return c.isCrop && c.totalElems <= 64ULL && c.S0 > 1u && ((c.S1 * c.S2) & 7u) == 0u && xyAl32;
}

inline bool BseTryTinySmallXF32(const BseHostCtx& c, int32_t& status)
{
    if (!c.metaAligned32 || c.B != 1u || c.isFp16 || c.xTotalBytes > 32768ULL) {
        return false;
    }
    const uint64_t xAddr = reinterpret_cast<uint64_t>(c.x);
    const uint64_t yAddr = reinterpret_cast<uint64_t>(c.y);
    const uint32_t xAlFlag = (((xAddr | c.xTotalBytes) & 31ULL) == 0ULL) ? 0x80000000u : 0u;
    const uint32_t xBytesFlag = static_cast<uint32_t>(c.xTotalBytes) | xAlFlag;
    const bool xyAl32 = (((xAddr | yAddr | c.xTotalBytes | c.totalBytes) & 31ULL) == 0ULL);
    if (BseCanTinyVgather(c, xyAl32)) {
        status = BseToAclStatus(aclrtlaunch_body_slice_tiny1_smallx_vgather_f32(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012,
            static_cast<uint32_t>(c.xTotalBytes >> 5), static_cast<uint32_t>(c.totalBytes >> 5)));
        return true;
    }
    if (!c.isCrop && c.totalElems <= 16ULL && c.S1 == 1u && c.S2 == 1u) {
        status = BseToAclStatus(aclrtlaunch_body_slice_tiny1_smallx_pad_f32(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.S0, xBytesFlag, c.padWord));
        return true;
    }
    if (c.isCrop && ((c.S1 == 1u && c.S2 == 1u) || c.totalElems <= 16ULL)) {
        status = BseToAclStatus(aclrtlaunch_body_slice_tiny1_smallx_crop_f32(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012,
            xBytesFlag, static_cast<uint32_t>(c.totalBytes)));
        return true;
    }
    return false;
}

inline int32_t BseLaunchTinyCrop(const BseHostCtx& c)
{
    if (c.metaAligned32 && c.B == 1u && !c.isFp16 && c.S2 <= 8u && c.totalRows >= 4ULL && c.totalRows <= 256ULL) {
        return BseToAclStatus(aclrtlaunch_body_slice_tiny1_crop_2d_f32(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012));
    }
    const uint32_t totalPlanes = c.B * c.S0;
    uint32_t tinyBlks = 1u;
    const bool nat32Ok = c.metaAligned32 && !c.isFp16 && ((c.D2 & 7u) == 0u) && c.S2 <= 16u;
    if (c.B >= 2u && c.totalRows >= 24ULL && c.totalBytes >= 512ULL) {
        tinyBlks = (c.B < c.singleWave) ? c.B : c.singleWave;
        if (tinyBlks > totalPlanes) {
            tinyBlks = totalPlanes;
        }
    }
    const uint64_t wk = static_cast<uint64_t>(totalPlanes / tinyBlks) |
                        (static_cast<uint64_t>(totalPlanes % tinyBlks) << 16);
    if (nat32Ok) {
        return BseToAclStatus(aclrtlaunch_body_slice_tiny_crop_nat32_2d_f32(
            tinyBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
    }
    return BseToAclStatus(aclrtlaunch_body_slice_tiny_crop_gen(
        tinyBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
}

inline int32_t BseLaunchTinyPad(const BseHostCtx& c)
{
    if (c.xTotalBytes <= 32768ULL) {
        return BseToAclStatus(aclrtlaunch_body_slice_tiny_smallx_pad_gen(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, c.padWord));
    }
    const bool yAl32 = (((reinterpret_cast<uint64_t>(c.y) | c.totalBytes) & 31ULL) == 0ULL);
    if (c.metaAligned32 && c.B == 1u && !c.isFp16 && yAl32) {
        const uint32_t nBlks = static_cast<uint32_t>(c.totalBytes >> 5);
        const uint32_t vReps = static_cast<uint32_t>((c.totalBytes + 255ULL) >> 8);
        return BseToAclStatus(aclrtlaunch_body_slice_tiny1_largex_pad_f32(
            1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012, nBlks | (vReps << 16), c.padWord));
    }
    return BseToAclStatus(aclrtlaunch_body_slice_tiny_largex_pad(
        1u, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, c.padWord));
}

inline int32_t BseDispatchTiny(const BseHostCtx& c)
{
    int32_t status = ACL_SUCCESS;
    if (BseTryTinySmallXF32(c, status)) {
        return status;
    }
    return c.isCrop ? BseLaunchTinyCrop(c) : BseLaunchTinyPad(c);
}

inline uint32_t BseSelectM2aSlotBytes(uint64_t perCoreBytes)
{
    uint32_t slotBytes = 90112u;
    if (perCoreBytes > 16384ULL && perCoreBytes <= 131072ULL) {
        const uint32_t target = static_cast<uint32_t>((perCoreBytes + 1ULL) >> 1);
        slotBytes = (target + 511u) & ~511u;
        slotBytes = (slotBytes < 8192u) ? 8192u : slotBytes;
    } else if (perCoreBytes > 131072ULL && perCoreBytes <= 262144ULL) {
        const uint32_t target = static_cast<uint32_t>((perCoreBytes + 2ULL) / 3ULL);
        slotBytes = (target + 511u) & ~511u;
        slotBytes = (slotBytes < 16384u) ? 16384u : slotBytes;
    }
    return (slotBytes > 90112u) ? 90112u : slotBytes;
}

inline bool BseTryDispatchM2a(const BseHostCtx& c, int32_t& status)
{
    const uint64_t chunks512 = (c.totalBytes + 511ULL) >> 9;
    uint32_t m2aBlks = (static_cast<uint64_t>(c.blockNum) > chunks512)
        ? static_cast<uint32_t>(chunks512) : c.blockNum;
    m2aBlks = (m2aBlks == 0u) ? 1u : m2aBlks;
    if (c.S2 != c.D2 || (c.S0 != 1u && c.S1 != c.D1) || (chunks512 / m2aBlks) >= (1ULL << 24) || m2aBlks >= 4096u) {
        return false;
    }
    const uint32_t wPer = static_cast<uint32_t>(chunks512 / m2aBlks);
    const uint32_t wRem = static_cast<uint32_t>(chunks512 % m2aBlks);
    const uint64_t perCoreBytes = (static_cast<uint64_t>(wPer) + (wRem != 0u ? 1ULL : 0ULL)) << 9;
    const uint32_t slotBytes = BseSelectM2aSlotBytes(perCoreBytes);
    const uint64_t wk = static_cast<uint64_t>(wPer) |
                        (static_cast<uint64_t>(wRem) << 24) |
                        (static_cast<uint64_t>(slotBytes) << 36);
    const bool fullAl32 = (((reinterpret_cast<uint64_t>(c.x) | reinterpret_cast<uint64_t>(c.y) | c.totalBytes) & 31ULL) == 0ULL);
    if (c.B == 1u && c.S0 == c.D0 && c.S1 == c.D1 && c.S2 == c.D2 && fullAl32) {
        status = BseToAclStatus(aclrtlaunch_body_slice_main_m2a_full(
            m2aBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
        return true;
    }
    status = BseToAclStatus(aclrtlaunch_body_slice_main_m2a(
        m2aBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
    return true;
}

inline bool BseCanUseVorCommon(const BseHostCtx& c)
{
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t srcRowBytes = c.D2 * c.elemBytes;
    const bool xyAl32 = (((reinterpret_cast<uint64_t>(c.x) | reinterpret_cast<uint64_t>(c.y)) & 31ULL) == 0ULL);
    return ((srcRowBytes & 31u) == 0u) && ((srcRowBytes >> 5) <= 255u) &&
           ((rowBytes & 31u) == 0u) && (rowBytes <= 512u) &&
           (c.D2 <= 2u * c.S2) && (c.S1 > 1u) && (c.D2 <= 256u) && xyAl32;
}

inline uint32_t BseMin3(uint32_t a, uint32_t b, uint32_t d)
{
    uint32_t m = (a < b) ? a : b;
    return (d < m) ? d : m;
}

inline uint32_t BseClampCap(uint32_t cap, uint32_t targetCap)
{
    uint32_t v = (cap > targetCap) ? targetCap : cap;
    return (v == 0u) ? 1u : v;
}

inline bool BseBuildVorPlanesWork(const BseHostCtx& c, uint32_t& outBlks, uint64_t& outWk)
{
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t srcRowBytes = c.D2 * c.elemBytes;
    const uint32_t totalPlanes = c.B * c.S0;
    const uint64_t planeOutB64 = static_cast<uint64_t>(c.S1) * rowBytes;
    const uint32_t planeInFull = c.S1 * srcRowBytes;
    const uint32_t planeMaskB = c.S1 * (c.D2 >> 3);
    if (c.S1 > 255u || planeInFull > 55296u || planeOutB64 > 32768ULL ||
        planeMaskB > 5120u || totalPlanes < 1u || totalPlanes >= 65536u) {
        return false;
    }
    const uint32_t planeOutB = static_cast<uint32_t>(planeOutB64);
    uint32_t blks = (c.blockNum > totalPlanes) ? totalPlanes : c.blockNum;
    blks = (blks == 0u) ? 1u : blks;
    const uint32_t wPer = totalPlanes / blks;
    const uint32_t wRem = totalPlanes % blks;
    const uint32_t myMax = wPer + (wRem != 0u ? 1u : 0u);
    uint32_t vorCap = BseMin3(63488u / planeInFull, 32768u / planeOutB, 255u / c.S1);
    uint32_t shCap = BseMin3(55296u / planeInFull, 38144u / planeOutB, 5120u / (planeMaskB > 0u ? planeMaskB : 1u));
    uint32_t vorTarget = (myMax + 3u) >> 2;
    uint32_t shTarget = vorTarget;
    if (myMax <= 4u) {
        vorTarget = (planeOutB <= 12288u && myMax >= 3u) ? 2u : 1u;
        shTarget = (planeOutB <= 8192u && myMax >= 3u) ? 2u : 1u;
    }
    vorCap = BseClampCap(vorCap, vorTarget);
    shCap = BseClampCap(shCap, shTarget);
    outBlks = blks;
    outWk = static_cast<uint64_t>(wPer) | (static_cast<uint64_t>(wRem) << 16) |
            (static_cast<uint64_t>(vorCap) << 32) | (static_cast<uint64_t>(shCap) << 48);
    return true;
}

inline bool BseBuildRowSplitWork(
    const BseHostCtx& c, uint32_t initMaxRows, uint32_t rowBytes,
    uint32_t& outBlks, uint64_t& outWk)
{
    uint32_t blks = (static_cast<uint64_t>(c.blockNum) > c.totalRows)
        ? static_cast<uint32_t>(c.totalRows) : c.blockNum;
    blks = (blks == 0u) ? 1u : blks;
    const uint64_t rPer64 = c.totalRows / blks;
    const uint64_t rRem64 = c.totalRows % blks;
    if (rPer64 >= (1ULL << 24) || blks >= 4096u) {
        return false;
    }
    uint32_t maxRowsSlot = (initMaxRows == 0u) ? 1u : initMaxRows;
    const uint64_t myMax = rPer64 + (rRem64 != 0ULL ? 1ULL : 0ULL);
    const uint64_t targetRows = (myMax * rowBytes > 65536ULL && myMax >= 8ULL)
        ? ((myMax + 7ULL) >> 3)
        : ((myMax >= 4ULL) ? ((myMax + 3ULL) >> 2) : ((myMax + 1ULL) >> 1));
    if (myMax >= 2ULL && maxRowsSlot > targetRows) {
        maxRowsSlot = static_cast<uint32_t>(targetRows);
    }
    if (maxRowsSlot > 65535u) {
        maxRowsSlot = 65535u;
    }
    outBlks = blks;
    outWk = (rPer64 & 0xFFFFFFULL) | ((rRem64 & 0xFFFULL) << 24) | (static_cast<uint64_t>(maxRowsSlot) << 36);
    return true;
}

inline bool BseBuildGroupRange(
    const BseHostCtx& c, uint32_t& outBlks, uint64_t& outPer, uint64_t& outRem, uint32_t& outShift)
{
    outShift = c.isFp16 ? 4u : 3u;
    const uint64_t grpMask = (1ULL << outShift) - 1ULL;
    const uint64_t totalGroups = (c.totalRows + grpMask) >> outShift;
    uint32_t blks = (static_cast<uint64_t>(c.blockNum) > totalGroups)
        ? static_cast<uint32_t>(totalGroups) : c.blockNum;
    blks = (blks == 0u) ? 1u : blks;
    outPer = totalGroups / blks;
    outRem = totalGroups % blks;
    outBlks = blks;
    return outPer < (1ULL << 24) && blks < 4096u;
}

inline bool BseTryDispatchVorCrop(const BseHostCtx& c, uint64_t invPack, int32_t& status)
{
    if (!BseCanUseVorCommon(c)) {
        return false;
    }
    uint32_t vorBlks = 1u;
    uint64_t wk = 0ULL;
    if (BseBuildVorPlanesWork(c, vorBlks, wk)) {
        status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_vor_planes(
            vorBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
        return true;
    }
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t srcRowBytes = c.D2 * c.elemBytes;
    if (rowBytes > 256u) {
        return false;
    }
    const uint32_t maxByIn = 63488u / srcRowBytes;
    const uint32_t maxByOut = 32768u / rowBytes;
    const uint32_t initMax = (maxByIn < maxByOut) ? maxByIn : maxByOut;
    if (BseBuildRowSplitWork(c, initMax, rowBytes, vorBlks, wk)) {
        status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_vor_rows(
            vorBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk, invPack));
        return true;
    }
    return false;
}

inline bool BseTryDispatchBulkUnaligned(const BseHostCtx& c, uint64_t invPack, int32_t& status)
{
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t srcRowBytes = c.D2 * c.elemBytes;
    const bool xyAl32 = (((reinterpret_cast<uint64_t>(c.x) | reinterpret_cast<uint64_t>(c.y)) & 31ULL) == 0ULL);
    if (((srcRowBytes & 31u) != 0u) || ((rowBytes & 31u) == 0u) ||
        rowBytes > 1024u || c.D2 > 2u * c.S2 || c.S1 <= 1u || c.D2 > 256u || !xyAl32) {
        return false;
    }
    uint32_t bBlks = 1u;
    uint32_t grpShift = 3u;
    uint64_t gPer64 = 0ULL;
    uint64_t gRem64 = 0ULL;
    if (!BseBuildGroupRange(c, bBlks, gPer64, gRem64, grpShift)) {
        return false;
    }
    const uint64_t wk = (gPer64 & 0xFFFFFFULL) | ((gRem64 & 0xFFFULL) << 24);
    status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_bulk_unaligned(
        bBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk, invPack));
    return true;
}

inline uint32_t BseSelect2DPlanesSlot(uint64_t planeOutB64, uint32_t pMax)
{
    const uint64_t safePlane = (planeOutB64 > 0ULL) ? planeOutB64 : 1ULL;
    uint32_t effSlot = static_cast<uint32_t>(81920ULL / safePlane);
    effSlot = (effSlot == 0u) ? 1u : effSlot;
    if (planeOutB64 > 4096ULL) {
        effSlot = 1u;
    } else if (pMax <= effSlot && pMax >= 2u && pMax * planeOutB64 > 8192ULL) {
        effSlot = (pMax >= 4u) ? (pMax >> 1) : 1u;
    } else if (planeOutB64 == 4096ULL && effSlot > 2u) {
        effSlot = 2u;
    }
    return (effSlot > 65535u) ? 65535u : effSlot;
}

inline bool BseTryDispatch2DPlanes(const BseHostCtx& c, int32_t& status)
{
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t totalPlanes = c.B * c.S0;
    const uint64_t planeOutB64 = static_cast<uint64_t>(c.S1) * rowBytes;
    if (((rowBytes & 31u) != 0u) || planeOutB64 > 81920ULL || c.totalBytes > 2097152ULL ||
        c.S1 > 4095u || totalPlanes < 1u || totalPlanes >= 65536u) {
        return false;
    }
    uint32_t pBlks = (c.blockNum < totalPlanes) ? c.blockNum : totalPlanes;
    pBlks = (pBlks == 0u) ? 1u : pBlks;
    const uint32_t wPer = totalPlanes / pBlks;
    const uint32_t wRem = totalPlanes % pBlks;
    const uint32_t effSlot = BseSelect2DPlanesSlot(planeOutB64, wPer + (wRem != 0u ? 1u : 0u));
    const uint64_t wk = static_cast<uint64_t>(wPer) | (static_cast<uint64_t>(wRem) << 16) |
                        (static_cast<uint64_t>(effSlot) << 32);
    status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_2d_planes(
        pBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk));
    return true;
}

inline bool BseTryDispatch2DRowsOrUnaligned(const BseHostCtx& c, uint64_t invPack, int32_t& status)
{
    const uint32_t rowBytes = c.S2 * c.elemBytes;
    const uint32_t alignedRow = (rowBytes + 31u) & ~31u;
    if (((rowBytes & 31u) == 0u) && (rowBytes <= 81920u)) {
        uint32_t d2Blks = 1u;
        uint64_t wk = 0ULL;
        if (BseBuildRowSplitWork(c, 81920u / rowBytes, rowBytes, d2Blks, wk)) {
            status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_2d_rows(
                d2Blks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk, invPack));
            return true;
        }
    }
    if (((rowBytes & 31u) != 0u) && (alignedRow <= 40960u)) {
        uint32_t uBlks = 1u;
        uint32_t grpShift = 3u;
        uint64_t gPer64 = 0ULL;
        uint64_t gRem64 = 0ULL;
        if (BseBuildGroupRange(c, uBlks, gPer64, gRem64, grpShift)) {
            uint32_t maxRowsSlot = 40960u / alignedRow;
            maxRowsSlot = (maxRowsSlot == 0u) ? 1u : maxRowsSlot;
            const uint64_t myMaxRows = (gPer64 + (gRem64 != 0ULL ? 1ULL : 0ULL)) << grpShift;
            if (myMaxRows >= 2ULL && maxRowsSlot >= myMaxRows) {
                maxRowsSlot = static_cast<uint32_t>((myMaxRows + 1ULL) >> 1);
            }
            maxRowsSlot = (maxRowsSlot > 65535u) ? 65535u : maxRowsSlot;
            const uint64_t wk = (gPer64 & 0xFFFFFFULL) | ((gRem64 & 0xFFFULL) << 24) |
                                (static_cast<uint64_t>(maxRowsSlot) << 36);
            status = BseToAclStatus(aclrtlaunch_body_slice_main_m3_unaligned(
                uBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk, invPack));
            return true;
        }
    }
    return false;
}

inline bool BseTryDispatchCropPacked(const BseHostCtx& c, int32_t& status)
{
    const uint32_t invS1 = (c.S1 >= 2u) ? static_cast<uint32_t>((1ULL << 32) / c.S1) : 0u;
    const uint64_t planeRows64 = static_cast<uint64_t>(c.S0) * c.S1;
    const uint32_t invS01 = (c.B > 1u && planeRows64 >= 2ULL && planeRows64 < (1ULL << 32))
        ? static_cast<uint32_t>((1ULL << 32) / planeRows64) : 0u;
    const uint64_t invPack = static_cast<uint64_t>(invS1) | (static_cast<uint64_t>(invS01) << 32);
    if (BseTryDispatchM2a(c, status)) {
        return true;
    }
    if (BseTryDispatchVorCrop(c, invPack, status)) {
        return true;
    }
    if (BseTryDispatchBulkUnaligned(c, invPack, status)) {
        return true;
    }
    if (BseTryDispatch2DPlanes(c, status)) {
        return true;
    }
    return BseTryDispatch2DRowsOrUnaligned(c, invPack, status);
}

inline bool BseTryDispatchPadPacked(const BseHostCtx& c, int32_t& status)
{
    if (!BseCanUseVorCommon(c)) {
        return false;
    }
    uint32_t padBlks = 1u;
    uint64_t wk = 0ULL;
    if (!BseBuildVorPlanesWork(c, padBlks, wk)) {
        return false;
    }
    status = BseToAclStatus(aclrtlaunch_body_slice_main_pad_vor(
        padBlks, c.stream, c.x, c.starts, c.steps, c.y, c.d012, c.s012bf, wk, c.padWord));
    return true;
}

inline int32_t BseLaunchMainGen(const BseHostCtx& c)
{
    MainPlan plan;
    plan.B = c.B;
    plan.D0 = c.D0;
    plan.D1 = c.D1;
    plan.D2 = c.D2;
    plan.S0 = c.S0;
    plan.S1 = c.S1;
    plan.S2 = c.S2;
    plan.flags = c.flags;
    plan.padWord = c.padWord;
    return BseToAclStatus(aclrtlaunch_body_slice_main_gen(
        c.blockNum, c.stream, c.x, c.starts, c.steps, c.y, &plan));
}

inline void BseInitBaseCtx(
    BseHostCtx& ctx, void* x, void* starts, void* steps, void* y,
    int64_t batch, int64_t d0, int64_t d1, int64_t d2,
    int64_t s0, int64_t s1, int64_t s2,
    bool isFp16, const char* mode, int64_t availableCoreNum, void* stream)
{
    ctx.x = x;
    ctx.starts = starts;
    ctx.steps = steps;
    ctx.y = y;
    ctx.stream = reinterpret_cast<aclrtStream>(stream);
    ctx.B = static_cast<uint32_t>(batch);
    ctx.D0 = static_cast<uint32_t>(d0);
    ctx.D1 = static_cast<uint32_t>(d1);
    ctx.D2 = static_cast<uint32_t>(d2);
    ctx.S0 = static_cast<uint32_t>(s0);
    ctx.S1 = static_cast<uint32_t>(s1);
    ctx.S2 = static_cast<uint32_t>(s2);
    ctx.isFp16 = isFp16;
    ctx.isCrop = (mode != nullptr) && (std::strcmp(mode, "crop") == 0);
    ctx.elemBytes = isFp16 ? 2u : 4u;
    ctx.avail = static_cast<uint32_t>(availableCoreNum);
    ctx.totalRows = static_cast<uint64_t>(ctx.B) * ctx.S0 * ctx.S1;
    ctx.totalElems = ctx.totalRows * ctx.S2;
    ctx.totalBytes = ctx.totalElems * ctx.elemBytes;
}

inline int32_t BseDispatchNonEmpty(BseHostCtx& ctx, float padValue)
{
    BseFinalizeCtx(ctx, padValue);
    if (ctx.totalElems <= 512ULL && ctx.fitsPacked) {
        return BseDispatchTiny(ctx);
    }
    int32_t status = ACL_SUCCESS;
    if (ctx.fitsPacked && ctx.metaAligned32) {
        const bool ok = ctx.isCrop ? BseTryDispatchCropPacked(ctx, status) : BseTryDispatchPadPacked(ctx, status);
        if (ok) {
            return status;
        }
    }
    return BseLaunchMainGen(ctx);
}

}  // namespace

extern "C" int32_t aclnnBodySliceExtract(
    void* x, void* starts, void* sizes, void* steps, void* y,
    int64_t batch, int64_t d0, int64_t d1, int64_t d2,
    int64_t s0, int64_t s1, int64_t s2,
    bool isFp16, const char* mode, float padValue,
    int64_t availableCoreNum, void* stream)
{
    (void)sizes;
    if (!stream || availableCoreNum < 1 || !BseValidateMode(mode) ||
        !BseValidateDims(batch, d0, d1, d2, s0, s1, s2)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    BseHostCtx ctx;
    BseInitBaseCtx(ctx, x, starts, steps, y, batch, d0, d1, d2, s0, s1, s2, isFp16, mode, availableCoreNum, stream);
    if (ctx.totalBytes == 0ULL) {
        return BseToAclStatus(aclrtlaunch_body_slice_empty(1u, ctx.stream));
    }
    if (!x || !starts || !steps || !y) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return BseDispatchNonEmpty(ctx, padValue);
}
