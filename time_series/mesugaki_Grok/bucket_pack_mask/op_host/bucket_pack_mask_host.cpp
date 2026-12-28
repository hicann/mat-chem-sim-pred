/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bucket_pack_mask_host.h"
#include "bucket_pack_mask_tiling.h"

#include <cstdint>
#include <cstring>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_bucket_noop(uint32_t blockDim, aclrtStream stream);
uint32_t aclrtlaunch_bucket_empty_tiny(uint32_t blockDim, aclrtStream stream, void* inverse, uint32_t bytes);
uint32_t aclrtlaunch_bucket_empty_wide(uint32_t blockDim, aclrtStream stream, void* inverse, uint32_t B);
uint32_t aclrtlaunch_bucket_id_tiny64_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t meta);
uint32_t aclrtlaunch_bucket_id_tiny64_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t meta);
uint32_t aclrtlaunch_bucket_id_large_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t dataBytes, uint64_t bcPack);
uint32_t aclrtlaunch_bucket_id_large_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t dataBytes, uint64_t bcPack);
uint32_t aclrtlaunch_bucket_tiny_g1_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_g1_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_vg64_k2_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_vg128_k2_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_d_gk_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t aclrtlaunch_bucket_tiny_d_gk_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t aclrtlaunch_bucket_tiny_vg_gk_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_vg_gk_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1);
uint32_t aclrtlaunch_bucket_tiny_d_k4_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t aclrtlaunch_bucket_tiny_d_k4_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t aclrtlaunch_bucket_tiny_k16_direct(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, PlanK16* p);
uint32_t aclrtlaunch_bucket_large_k4_b1k_f32(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, LargeK4Plan* p);
uint32_t aclrtlaunch_bucket_large_k4_b1k_f16(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, LargeK4Plan* p);
uint32_t aclrtlaunch_bucket_large_k4(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, LargeK4Plan* p);
uint32_t aclrtlaunch_bucket_large_k16_b1k(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, PlanK16* p);
uint32_t aclrtlaunch_bucket_large_k16_b8k(uint32_t blockDim, aclrtStream stream, void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps, PlanK16* p);
}

namespace {

struct BpmHostCtx {
    void* seqs;
    void* offsets;
    void* packed;
    void* mask;
    void* inverse;
    void* caps;
    aclrtStream stream;
    const int64_t* boundaries;
    uint32_t batch;
    uint32_t sumLen;
    uint32_t channels;
    uint32_t elemBytes;
    uint32_t rowBytes;
    uint32_t numBuckets;
    uint32_t cap;
    uint32_t kLen;
    uint32_t avail;
    uint32_t singleWave;
    uint32_t tinyWave;
    uint32_t padWord;
    uint64_t seqsBytes;
    uint64_t packedElems;
    uint64_t packedBytes;
    uint64_t maskBytes;
    bool seqsAligned32;
};

inline uint32_t BpmFloatBits(float val)
{
    union {
        float f;
        uint32_t u;
    } conv{val};
    return conv.u;
}

inline uint16_t BpmHalfBits(uint32_t bits)
{
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 255u;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? ((mant >> 13) | 0x200u) : 0u));
    }
    if (exp > 142u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp >= 113u) {
        uint32_t v = ((exp - 112u) << 10) | (mant >> 13);
        const uint32_t r = mant & 8191u;
        if (r > 4096u || (r == 4096u && (v & 1u))) {
            ++v;
        }
        return static_cast<uint16_t>(sign | v);
    }
    if (exp < 102u) {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t shift = 126u - exp;
    const uint32_t sig = mant | 0x800000u;
    uint32_t v = sig >> shift;
    const uint32_t r = sig & ((1u << shift) - 1u);
    const uint32_t mid = 1u << (shift - 1u);
    if (r > mid || (r == mid && (v & 1u))) {
        ++v;
    }
    return static_cast<uint16_t>(sign | v);
}

inline int32_t BpmClampBound(int64_t v)
{
    if (v <= 0LL) {
        return 0;
    }
    if (v >= 0x7FFFFFFFLL) {
        return 0x7FFFFFFF;
    }
    return static_cast<int32_t>(v);
}

inline uint32_t BpmClampSmallBound(int64_t v, uint32_t sumLen)
{
    if (v <= 0LL) {
        return 0u;
    }
    if (v >= static_cast<int64_t>(sumLen)) {
        return sumLen;
    }
    return static_cast<uint32_t>(v);
}

inline uint64_t BpmPackPair(uint32_t lo, uint32_t hi)
{
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

inline int32_t BpmToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline bool BpmValidateBounds(const int64_t* boundaries, int64_t boundariesLen)
{
    if (!boundaries || boundariesLen < 1 || boundariesLen > 16) {
        return false;
    }
    for (int64_t i = 0; i < boundariesLen; ++i) {
        if (boundaries[i] < 1 || (i > 0 && boundaries[i] <= boundaries[i - 1])) {
            return false;
        }
    }
    return true;
}

inline bool BpmValidateDims(
    int64_t batch, int64_t sumLen, int64_t channels, int64_t numBuckets, int64_t cap)
{
    if (batch < 0 || batch > 8192 || sumLen < 0 || sumLen > 4194304) {
        return false;
    }
    if (channels < 1 || channels > 256 || numBuckets < 0 || numBuckets > 16 || cap < 0) {
        return false;
    }
    if (sumLen > (1LL << 28) / channels) {
        return false;
    }
    if (numBuckets > 0 && cap > 0 && numBuckets * cap > (1LL << 28) / channels) {
        return false;
    }
    return true;
}

inline uint32_t BpmChooseBlockNum(const BpmHostCtx& ctx, uint64_t capChunks)
{
    const uint64_t totalWork = ctx.packedBytes + ctx.maskBytes + (static_cast<uint64_t>(ctx.batch) << 2);
    const uint32_t maxCores = (totalWork > (512ULL << 10)) ? ctx.avail : ctx.singleWave;
    uint64_t want = (totalWork + 16383ULL) >> 14;
    if (want < 1ULL) {
        want = 1ULL;
    }
    if (capChunks > 0ULL && want > capChunks) {
        want = capChunks;
    }
    uint32_t blockNum = (want > maxCores) ? maxCores : static_cast<uint32_t>(want);
    return (blockNum == 0u) ? 1u : blockNum;
}

inline uint32_t BpmComputePadReps(const BpmHostCtx& ctx)
{
    const uint32_t maxPadBytes = (ctx.numBuckets > 1u && ctx.rowBytes > 0u) ? (ctx.cap * ctx.rowBytes) : 0u;
    uint32_t padReps = (maxPadBytes > 0u) ? ((maxPadBytes + 255u) >> 8) : 0u;
    return (padReps > 128u) ? 128u : padReps;
}

inline int32_t BpmLaunchEmpty(const BpmHostCtx& ctx)
{
    if (ctx.batch == 0u) {
        return BpmToAclStatus(aclrtlaunch_bucket_noop(ctx.tinyWave, ctx.stream));
    }
    if (!ctx.inverse) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (ctx.batch <= 64u) {
        return BpmToAclStatus(aclrtlaunch_bucket_empty_tiny(
            ctx.tinyWave, ctx.stream, ctx.inverse, ctx.batch << 2));
    }
    return BpmToAclStatus(aclrtlaunch_bucket_empty_wide(1u, ctx.stream, ctx.inverse, ctx.batch));
}

inline bool BpmTryLaunchIdentity(const BpmHostCtx& ctx, int32_t& status)
{
    if (!(ctx.numBuckets == 1u && ctx.cap == ctx.sumLen && ctx.sumLen > 0u)) {
        return false;
    }
    if (ctx.seqsAligned32 && ctx.batch <= 64u && ctx.cap <= 64u && ctx.packedBytes <= 32768ULL) {
        const uint64_t meta = static_cast<uint64_t>(ctx.batch) |
                              (static_cast<uint64_t>(ctx.cap) << 16) |
                              (ctx.packedBytes << 32);
        uint32_t rc = (ctx.elemBytes == 4u)
            ? aclrtlaunch_bucket_id_tiny64_f32(
                ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, meta)
            : aclrtlaunch_bucket_id_tiny64_f16(
                ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, meta);
        status = BpmToAclStatus(rc);
        return true;
    }
    const uint64_t dChunks = (ctx.packedBytes + 511ULL) >> 9;
    const uint32_t blockNum = BpmChooseBlockNum(ctx, dChunks);
    const uint64_t bcPack = BpmPackPair(ctx.batch, ctx.cap);
    uint32_t rc = (ctx.elemBytes == 4u)
        ? aclrtlaunch_bucket_id_large_f32(
            blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, ctx.packedBytes, bcPack)
        : aclrtlaunch_bucket_id_large_f16(
            blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, ctx.packedBytes, bcPack);
    status = BpmToAclStatus(rc);
    return true;
}

inline void BpmPreparePadAndFold(BpmHostCtx& ctx, float padValue)
{
    const uint32_t fbits = BpmFloatBits(padValue);
    ctx.padWord = (ctx.elemBytes == 2u)
        ? (static_cast<uint32_t>(BpmHalfBits(fbits)) * 0x00010001u)
        : fbits;
    const uint64_t ptrMask = reinterpret_cast<uint64_t>(ctx.seqs) | reinterpret_cast<uint64_t>(ctx.packed);
    if (ctx.elemBytes == 2u && ctx.channels > 0u && (ctx.channels & 1u) == 0u && (ptrMask & 3ULL) == 0ULL) {
        ctx.channels >>= 1;
        ctx.elemBytes = 4u;
        ctx.packedElems >>= 1;
    }
}

inline bool BpmTryLaunchTinyG1(const BpmHostCtx& ctx, int32_t& status)
{
    const uint64_t maxElems = (ctx.elemBytes == 4u) ? 64ULL : 128ULL;
    if (!ctx.seqsAligned32 || ctx.numBuckets != 1u || ctx.batch > 64u || ctx.cap > 64u) {
        return false;
    }
    if (ctx.channels > 128u || ctx.kLen == 0u || ctx.seqsBytes > 32768ULL || ctx.packedElems > maxElems) {
        return false;
    }
    const int32_t bMaxG1 = BpmClampBound(ctx.boundaries[ctx.kLen - 1u]);
    const uint64_t a0 = static_cast<uint64_t>(ctx.batch) |
                        (static_cast<uint64_t>(ctx.channels) << 8) |
                        (static_cast<uint64_t>(ctx.cap) << 16) |
                        (ctx.seqsBytes << 32) |
                        (ctx.packedElems << 48);
    const uint64_t a1 = static_cast<uint64_t>(static_cast<uint32_t>(bMaxG1));
    uint32_t rc = (ctx.elemBytes == 4u)
        ? aclrtlaunch_bucket_tiny_g1_f32(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1)
        : aclrtlaunch_bucket_tiny_g1_f16(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1);
    status = BpmToAclStatus(rc);
    return true;
}

inline bool BpmTryLaunchTinyVgK2(const BpmHostCtx& ctx, int32_t& status)
{
    if (!ctx.seqsAligned32 || ctx.numBuckets != 2u || ctx.kLen != 2u || ctx.batch > 64u) {
        return false;
    }
    if (ctx.sumLen > 32768u || ctx.seqsBytes > 32768ULL) {
        return false;
    }
    const uint32_t sb0 = BpmClampSmallBound(ctx.boundaries[0], ctx.sumLen);
    const uint32_t sb1 = BpmClampSmallBound(ctx.boundaries[1], ctx.sumLen);
    const uint64_t a1 = static_cast<uint64_t>(ctx.padWord) | (static_cast<uint64_t>(sb1) << 32);
    if (ctx.elemBytes == 4u && ctx.channels <= 64u && ctx.cap <= 32u && ctx.packedElems <= 64ULL) {
        const uint64_t a0 = static_cast<uint64_t>(ctx.batch) | (static_cast<uint64_t>(ctx.channels) << 7) |
                            (static_cast<uint64_t>(ctx.cap) << 14) | (ctx.seqsBytes << 20) |
                            (ctx.packedBytes << 36) | (static_cast<uint64_t>(sb0) << 45);
        status = BpmToAclStatus(aclrtlaunch_bucket_tiny_vg64_k2_f32(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1));
        return true;
    }
    if (ctx.elemBytes == 2u && ctx.channels <= 128u && ctx.cap <= 64u && ctx.packedElems <= 128ULL) {
        const uint64_t a0 = static_cast<uint64_t>(ctx.batch) | (static_cast<uint64_t>(ctx.channels) << 7) |
                            (static_cast<uint64_t>(ctx.cap) << 15) | (ctx.seqsBytes << 22) |
                            (ctx.packedBytes << 38) | (static_cast<uint64_t>(sb0) << 47);
        status = BpmToAclStatus(aclrtlaunch_bucket_tiny_vg128_k2_f16(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1));
        return true;
    }
    return false;
}

inline bool BpmTryLaunchTinyVgGk(const BpmHostCtx& ctx, int32_t& status)
{
    if (!ctx.seqsAligned32 || ctx.numBuckets != ctx.kLen || ctx.kLen > 4u || ctx.batch > 64u) {
        return false;
    }
    if (ctx.channels > 4095u || ctx.cap > 64u || ctx.sumLen > 32768u ||
        ctx.seqsBytes > 32768ULL || ctx.packedElems > 2048ULL || ctx.maskBytes > 64ULL) {
        return false;
    }
    uint32_t sb[4] = {0u, 0u, 0u, 0u};
    for (uint32_t k = 0u; k < 4u && k < ctx.kLen; ++k) {
        sb[k] = BpmClampSmallBound(ctx.boundaries[k], ctx.sumLen);
    }
    if (sb[0] > 1023u || sb[1] > 1023u) {
        return false;
    }
    const uint64_t a0 = static_cast<uint64_t>(ctx.batch) | (static_cast<uint64_t>(ctx.channels) << 7) |
                        (static_cast<uint64_t>(ctx.numBuckets - 1u) << 19) | (static_cast<uint64_t>(ctx.cap) << 21) |
                        (ctx.seqsBytes << 28) | (static_cast<uint64_t>(sb[0]) << 44) |
                        (static_cast<uint64_t>(sb[1]) << 54);
    const uint64_t a1 = static_cast<uint64_t>(ctx.padWord) |
                        (static_cast<uint64_t>(sb[2]) << 32) | (static_cast<uint64_t>(sb[3]) << 48);
    uint32_t rc = (ctx.elemBytes == 4u)
        ? aclrtlaunch_bucket_tiny_vg_gk_f32(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1)
        : aclrtlaunch_bucket_tiny_vg_gk_f16(
            ctx.tinyWave, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1);
    status = BpmToAclStatus(rc);
    return true;
}

inline bool BpmTryLaunchTinyDirectK4(const BpmHostCtx& ctx, const int32_t bnd4[4], int32_t& status)
{
    if (ctx.kLen > 4u || ctx.batch > 64u || ctx.packedBytes > 32768ULL || ctx.maskBytes > 4096ULL) {
        return false;
    }
    const uint32_t padReps = BpmComputePadReps(ctx);
    const uint64_t a1 = BpmPackPair(ctx.padWord, static_cast<uint32_t>(bnd4[0]));
    const uint64_t a2 = BpmPackPair(static_cast<uint32_t>(bnd4[1]), static_cast<uint32_t>(bnd4[2]));
    const uint64_t a3 = static_cast<uint64_t>(static_cast<uint32_t>(bnd4[3]));
    if (ctx.numBuckets == ctx.kLen && ctx.cap <= 4095u) {
        const uint64_t a0 = static_cast<uint64_t>(ctx.batch) | (static_cast<uint64_t>(ctx.numBuckets) << 8) |
                            (static_cast<uint64_t>(padReps) << 12) | (static_cast<uint64_t>(ctx.cap) << 20) |
                            (static_cast<uint64_t>(ctx.rowBytes) << 32);
        uint32_t rc = (ctx.elemBytes == 4u)
            ? aclrtlaunch_bucket_tiny_d_gk_f32(
                1u, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1, a2, a3)
            : aclrtlaunch_bucket_tiny_d_gk_f16(
                1u, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1, a2, a3);
        status = BpmToAclStatus(rc);
        return true;
    }
    const uint64_t a0 = static_cast<uint64_t>(ctx.batch) | (static_cast<uint64_t>(padReps) << 8) |
                        (ctx.maskBytes << 16) | (static_cast<uint64_t>(ctx.rowBytes) << 32);
    uint32_t rc = (ctx.elemBytes == 4u)
        ? aclrtlaunch_bucket_tiny_d_k4_f32(
            1u, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1, a2, a3)
        : aclrtlaunch_bucket_tiny_d_k4_f16(
            1u, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, a0, a1, a2, a3);
    status = BpmToAclStatus(rc);
    return true;
}

inline PlanK16 BpmBuildPlanK16(
    const BpmHostCtx& ctx, const int32_t bnd16[16], uint32_t cores, uint64_t invCores)
{
    PlanK16 kp{};
    kp.invCores = invCores;
    kp.batch = ctx.batch;
    kp.rowBytes = ctx.rowBytes;
    kp.padWord = ctx.padWord;
    kp.flags = (ctx.elemBytes == 2u ? 1u : 0u) | (ctx.kLen << 1);
    kp.cores = cores;
    kp.bMax = (ctx.kLen > 0u) ? bnd16[ctx.kLen - 1u] : 0;
    kp.b0 = bnd16[0];   kp.b1 = bnd16[1];   kp.b2 = bnd16[2];   kp.b3 = bnd16[3];
    kp.b4 = bnd16[4];   kp.b5 = bnd16[5];   kp.b6 = bnd16[6];   kp.b7 = bnd16[7];
    kp.b8 = bnd16[8];   kp.b9 = bnd16[9];   kp.b10 = bnd16[10]; kp.b11 = bnd16[11];
    kp.b12 = bnd16[12]; kp.b13 = bnd16[13]; kp.b14 = bnd16[14]; kp.b15 = bnd16[15];
    return kp;
}

inline int32_t BpmLaunchLargeK4(
    const BpmHostCtx& ctx, const int32_t bnd4[4], uint32_t blockNum, uint64_t invCores)
{
    LargeK4Plan lp{};
    lp.invCores = invCores;
    lp.batch = ctx.batch;
    lp.rowBytes = ctx.rowBytes;
    lp.padWord = ctx.padWord;
    uint32_t rowShift = 32u;
    if (ctx.rowBytes > 0u && (ctx.rowBytes & (ctx.rowBytes - 1u)) == 0u) {
        rowShift = static_cast<uint32_t>(__builtin_ctz(ctx.rowBytes));
    }
    lp.elemShift = ctx.elemBytes | (rowShift << 8);
    lp.b0 = bnd4[0];
    lp.b1 = bnd4[1];
    lp.b2 = bnd4[2];
    lp.b3 = bnd4[3];
    lp.cores = blockNum;
    lp.sumLen = ctx.sumLen;
    if (ctx.batch <= 1024u) {
        uint32_t rc = (ctx.elemBytes == 4u)
            ? aclrtlaunch_bucket_large_k4_b1k_f32(
                blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &lp)
            : aclrtlaunch_bucket_large_k4_b1k_f16(
                blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &lp);
        return BpmToAclStatus(rc);
    }
    return BpmToAclStatus(aclrtlaunch_bucket_large_k4(
        blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &lp));
}

inline int32_t BpmDispatchNonEmpty(BpmHostCtx& ctx, float padValue)
{
    int32_t status = ACL_SUCCESS;
    if (BpmTryLaunchIdentity(ctx, status)) {
        return status;
    }
    BpmPreparePadAndFold(ctx, padValue);
    if (BpmTryLaunchTinyG1(ctx, status) || BpmTryLaunchTinyVgK2(ctx, status) ||
        BpmTryLaunchTinyVgGk(ctx, status)) {
        return status;
    }
    int32_t bnd4[4] = {0, 0, 0, 0};
    for (uint32_t k = 0u; k < 4u && k < ctx.kLen; ++k) {
        bnd4[k] = BpmClampBound(ctx.boundaries[k]);
    }
    if (BpmTryLaunchTinyDirectK4(ctx, bnd4, status)) {
        return status;
    }
    int32_t bnd16[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        bnd16[k] = (k < ctx.kLen) ? BpmClampBound(ctx.boundaries[k]) : 0x7FFFFFFF;
    }
    if (ctx.batch <= 64u && (ctx.seqsBytes + static_cast<uint64_t>(ctx.batch) * 32ULL) <= 163840ULL &&
        ctx.packedBytes <= 32768ULL) {
        PlanK16 kp = BpmBuildPlanK16(ctx, bnd16, 1u, 1ULL << 32);
        return BpmToAclStatus(aclrtlaunch_bucket_tiny_k16_direct(
            1u, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &kp));
    }
    const uint32_t blockNum = BpmChooseBlockNum(ctx, 0ULL);
    const uint64_t invCores = (1ULL << 32) / static_cast<uint64_t>(blockNum);
    if (ctx.kLen <= 4u) {
        return BpmLaunchLargeK4(ctx, bnd4, blockNum, invCores);
    }
    PlanK16 kp = BpmBuildPlanK16(ctx, bnd16, blockNum, invCores);
    uint32_t rc = (ctx.batch <= 1024u)
        ? aclrtlaunch_bucket_large_k16_b1k(
            blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &kp)
        : aclrtlaunch_bucket_large_k16_b8k(
            blockNum, ctx.stream, ctx.seqs, ctx.offsets, ctx.packed, ctx.mask, ctx.inverse, ctx.caps, &kp);
    return BpmToAclStatus(rc);
}

}  // namespace

extern "C" int32_t aclnnBucketPackMask(
    void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps,
    int64_t batch, int64_t sumLen, int64_t channels, int64_t numBuckets, int64_t cap,
    bool isFp16, const int64_t* boundaries, int64_t boundariesLen, float padValue,
    int64_t availableCoreNum, void* stream)
{
    if (!stream || availableCoreNum < 1 || !BpmValidateBounds(boundaries, boundariesLen) ||
        !BpmValidateDims(batch, sumLen, channels, numBuckets, cap)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    BpmHostCtx ctx{};
    ctx.seqs = seqs;
    ctx.offsets = offsets;
    ctx.packed = packed;
    ctx.mask = mask;
    ctx.inverse = inverse;
    ctx.caps = caps;
    ctx.stream = reinterpret_cast<aclrtStream>(stream);
    ctx.boundaries = boundaries;
    ctx.batch = static_cast<uint32_t>(batch);
    ctx.sumLen = static_cast<uint32_t>(sumLen);
    ctx.channels = static_cast<uint32_t>(channels);
    ctx.elemBytes = isFp16 ? 2u : 4u;
    ctx.rowBytes = ctx.channels * ctx.elemBytes;
    ctx.numBuckets = static_cast<uint32_t>(numBuckets);
    ctx.cap = static_cast<uint32_t>(cap);
    ctx.kLen = static_cast<uint32_t>(boundariesLen);
    ctx.avail = static_cast<uint32_t>(availableCoreNum);
    ctx.singleWave = (ctx.avail > 1u) ? (ctx.avail >> 1) : 1u;
    ctx.tinyWave = (ctx.singleWave > 24u) ? 24u : ctx.singleWave;
    if (ctx.numBuckets == 0u || ctx.batch == 0u) {
        return BpmLaunchEmpty(ctx);
    }
    if (!seqs || !offsets || !packed || !mask || !inverse || !caps) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ctx.seqsBytes = static_cast<uint64_t>(ctx.sumLen) * static_cast<uint64_t>(ctx.rowBytes);
    ctx.packedElems = static_cast<uint64_t>(ctx.numBuckets) * static_cast<uint64_t>(ctx.cap) *
                      static_cast<uint64_t>(ctx.channels);
    ctx.packedBytes = ctx.packedElems * static_cast<uint64_t>(ctx.elemBytes);
    ctx.maskBytes = static_cast<uint64_t>(ctx.numBuckets) * static_cast<uint64_t>(ctx.cap);
    ctx.seqsAligned32 = ((reinterpret_cast<uint64_t>(seqs) & 31ULL) == 0ULL);
    return BpmDispatchNonEmpty(ctx, padValue);
}
