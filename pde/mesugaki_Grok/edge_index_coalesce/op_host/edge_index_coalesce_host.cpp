/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "edge_index_coalesce_host.h"
#include "edge_index_coalesce_tiling.h"

#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_edge_coalesce_tiny(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kd);
uint32_t aclrtlaunch_edge_coalesce_tiny_cold(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kd);
uint32_t aclrtlaunch_edge_coalesce_n1(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kd);
uint32_t aclrtlaunch_edge_coalesce_u1(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kd);
uint32_t aclrtlaunch_edge_coalesce_u1_general(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kd);
uint32_t aclrtlaunch_edge_coalesce_u1_large_nomalloc(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t kdFlags);
uint32_t aclrtlaunch_edge_coalesce_u1_large_mc(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, void* ws, uint64_t kdFlags);
uint32_t aclrtlaunch_edge_coalesce_small512_uk_sh(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_uk_k30(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_noa(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* os, void* ot, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_dup2(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_fewdup(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_ub(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, SmallPlan* p);
uint32_t aclrtlaunch_edge_coalesce_small512_wide(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, SmallPlan* p);
uint32_t aclrtlaunch_edge_coalesce_small512_wide_dup2(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small512_wide_d256(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small2k_dup2(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, uint64_t meta);
uint32_t aclrtlaunch_edge_coalesce_small2k_mc(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, SmallPlan* p);
uint32_t aclrtlaunch_edge_coalesce_small4k_mc(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, SmallPlan* p);
uint32_t aclrtlaunch_edge_coalesce_large(
    uint32_t blockDim, aclrtStream stream,
    void* s, void* t, void* a, void* os, void* ot, void* oa, void* inv, void* ws, LargePlan* p);
}

namespace {

struct EicHostCtx {
    void* src;
    void* dst;
    void* attr;
    void* outSrc;
    void* outDst;
    void* outAttr;
    void* inverse;
    aclrtStream stream;
    uint32_t k;
    uint32_t outU;
    uint32_t d;
    uint32_t nodes;
    uint32_t singleWave;
    uint32_t nodeShift;
    uint32_t hintFlags;
};

inline int64_t EicQueryL2Bytes()
{
    static int64_t eicL2Cache = 0;
    if (eicL2Cache > 0) {
        return eicL2Cache;
    }
    int32_t devId = 0;
    int64_t capBytes = 0;
    const aclError dRet = aclrtGetDevice(&devId);
    if (dRet == ACL_SUCCESS &&
        aclrtGetDeviceInfo(devId, ACL_DEV_ATTR_L2_CACHE_SIZE, &capBytes) == ACL_SUCCESS &&
        capBytes > 0) {
        eicL2Cache = capBytes;
        return eicL2Cache;
    }
    eicL2Cache = 100663296LL;
    return eicL2Cache;
}

inline int32_t EicToStatus(uint32_t launchRc)
{
    return (launchRc == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchRc);
}

inline bool EicIsAligned32(const void* p0, const void* p1 = nullptr, const void* p2 = nullptr)
{
    const uintptr_t bits = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2);
    return (bits & 31ULL) == 0ULL;
}

inline uint32_t EicBitWidth(uint32_t val)
{
    uint32_t width = 0u;
    while (val != 0u) {
        val >>= 1;
        ++width;
    }
    return width;
}

inline uint32_t EicSelectWideD256Blocks(uint32_t singleWave)
{
    if (singleWave >= 20u) {
        return 20u;
    }
    if (singleWave >= 16u) {
        return 16u;
    }
    return (singleWave >= 14u) ? 14u : 10u;
}

inline uint32_t EicCalcAttrCores(uint64_t attrBytes, uint32_t k, uint32_t rowStep, uint32_t maxAttrCores)
{
    uint32_t want = maxAttrCores;
    if (attrBytes < 131072ULL) {
        const uint32_t byBytes = static_cast<uint32_t>((attrBytes + 16383ULL) / 16384ULL);
        const uint32_t safeRowStep = (rowStep > 0u) ? rowStep : 1u;
        const uint32_t byRows = (k + safeRowStep - 1u) / safeRowStep;
        want = (byBytes > byRows) ? byBytes : byRows;
        if (want < 2u && maxAttrCores >= 2u && k >= 64u) {
            want = 2u;
        }
        want = (want < 1u) ? 1u : ((want > maxAttrCores) ? maxAttrCores : want);
    }
    return want;
}

inline int32_t EicFinishWorkspaceCall(aclrtStream stream, void* ws, uint32_t launchRc)
{
    const aclError sret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(ws);
    if (launchRc != 0u) {
        return static_cast<int32_t>(launchRc);
    }
    return (sret == ACL_SUCCESS) ? ACL_SUCCESS : static_cast<int32_t>(sret);
}

inline bool EicDimsOutOfRange(
    int64_t numEdges, int64_t outUniqueEdges, int64_t attrDim, int64_t numNodes)
{
    if (numEdges < 0 || numEdges > 8388608 || numNodes < 1 || numNodes > 1048576) {
        return true;
    }
    if (attrDim < 0 || attrDim > 256 || outUniqueEdges < 0 || outUniqueEdges > numEdges) {
        return true;
    }
    return (numEdges * attrDim) > (1LL << 28);
}

inline int32_t EicValidateParams(
    const void* src, const void* dst, const void* attr,
    const void* outSrc, const void* outDst, const void* outAttr, const void* inverse,
    int64_t numEdges, int64_t outUniqueEdges, int64_t attrDim, int64_t numNodes,
    int64_t availableCoreNum, const void* stream)
{
    if (!stream || availableCoreNum < 1 || EicDimsOutOfRange(numEdges, outUniqueEdges, attrDim, numNodes)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (numEdges == 0) {
        return ACL_SUCCESS;
    }
    if (!src || !dst || !outSrc || !outDst || !inverse) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return (attrDim > 0 && (!attr || !outAttr)) ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

inline void EicPopulateHints(EicHostCtx& c)
{
    c.nodeShift = (c.nodes >= 2u && c.nodes <= 32768u) ? EicBitWidth(c.nodes - 1u) : 0u;
    uint32_t flags = (c.nodeShift << 8);
    if (c.outU > 1u && c.outU <= c.k) {
        flags |= (1u << 6);
        if (c.outU == c.k) {
            flags |= (1u << 7);
        }
    }
    c.hintFlags = flags;
}

inline int32_t EicLaunchTiny(const EicHostCtx& c)
{
    const uint64_t kd = edge_tiling::PackKD(c.k, c.d);
    if (c.k >= 1u && c.k <= 4u && c.d == 1u) {
        return EicToStatus(aclrtlaunch_edge_coalesce_tiny(
            1u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kd));
    }
    return EicToStatus(aclrtlaunch_edge_coalesce_tiny_cold(
        1u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kd));
}

inline int32_t EicLaunchSmallNodes1(const EicHostCtx& c)
{
    const bool fastN1 = (c.k >= 16u) && (c.d == 4u || c.d == 8u) &&
                        (c.singleWave >= 2u) && EicIsAligned32(c.attr);
    if (fastN1) {
        return EicToStatus(aclrtlaunch_edge_coalesce_n1(
            2u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse,
            edge_tiling::PackKD(c.k, c.d)));
    }
    const uint64_t kd = edge_tiling::PackKD(c.k, c.d) | (1ULL << 63);
    return EicToStatus(aclrtlaunch_edge_coalesce_u1_general(
        1u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kd));
}

inline int32_t EicLaunchSmallOutU1(const EicHostCtx& c)
{
    const bool fastU1 = (c.k >= 16u) && (c.d == 4u || c.d == 8u) &&
                        (c.singleWave >= 2u) && EicIsAligned32(c.src, c.dst, c.attr);
    const uint64_t kd = edge_tiling::PackKD(c.k, c.d);
    if (fastU1) {
        return EicToStatus(aclrtlaunch_edge_coalesce_u1(
            2u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kd));
    }
    return EicToStatus(aclrtlaunch_edge_coalesce_u1_general(
        1u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kd));
}

inline int32_t EicLaunchLargeU1(const EicHostCtx& c)
{
    const uint64_t attrBytes = static_cast<uint64_t>(c.k) * static_cast<uint64_t>(c.d) * 4ULL;
    const uint64_t kdFlags = edge_tiling::PackKD(c.k, c.d) | ((c.nodes == 1u) ? (1ULL << 63) : 0ULL);
    if (c.d == 0u || attrBytes <= (4ULL << 20)) {
        const uint32_t cap = (c.d == 0u) ? 16u : 8u;
        const uint32_t bn = (c.singleWave >= cap) ? cap : c.singleWave;
        return EicToStatus(aclrtlaunch_edge_coalesce_u1_large_nomalloc(
            bn, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, kdFlags));
    }
    const uint32_t bn = c.singleWave;
    const uint64_t wsBytes = (static_cast<uint64_t>(bn) * 256ULL * 4ULL + 511ULL) & ~511ULL;
    void* ws = nullptr;
    const aclError mret = aclrtMalloc(&ws, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (mret != ACL_SUCCESS || !ws) {
        return static_cast<int32_t>(mret != ACL_SUCCESS ? mret : ACL_ERROR_BAD_ALLOC);
    }
    const uint32_t rc = aclrtlaunch_edge_coalesce_u1_large_mc(
        bn, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, ws, kdFlags);
    return EicFinishWorkspaceCall(c.stream, ws, rc);
}

inline int32_t EicTrySmall512Uk(const EicHostCtx& c, bool& launched)
{
    if (c.nodeShift > 0u) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, c.d, c.outU, c.nodeShift, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_uk_sh(
            5u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    if (c.nodes <= edge_tiling::KEY30_MAX_NODES) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, c.d, c.outU, 0u, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_uk_k30(
            5u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    return ACL_SUCCESS;
}

inline int32_t EicLaunchSmall512D0(const EicHostCtx& c)
{
    if (c.k > 256u && c.singleWave >= 5u && c.outU == c.k) {
        bool launched = false;
        const int32_t rc = EicTrySmall512Uk(c, launched);
        if (launched) {
            return rc;
        }
    }
    if (c.k > 256u && c.singleWave >= 5u && c.outU > 1u && c.outU < c.k && c.nodeShift > 0u) {
        const uint64_t m = edge_tiling::PackSmallMeta(c.k, 0u, c.outU, c.nodeShift, 0u, 0u);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_noa(
            5u, c.stream, c.src, c.dst, c.outSrc, c.outDst, c.inverse, m));
    }
    const bool useMulti = (c.k >= 128u && c.singleWave >= 5u);
    const uint32_t bn = useMulti ? 5u : 1u;
    const uint32_t mode = useMulti ? ((1u << 4) | 4u) : 1u;
    SmallPlan p{c.k, 0u, c.nodes, mode | c.hintFlags, c.outU, 0u};
    return EicToStatus(aclrtlaunch_edge_coalesce_small512_ub(
        bn, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline int32_t EicTrySmall512UbFast(const EicHostCtx& c, bool& launched)
{
    const bool dPow2 = (c.d == 8u || c.d == 16u || c.d == 32u);
    const bool ukOk = (c.outU == c.k) && (c.d == 4u || dPow2) &&
                      (static_cast<uint64_t>(c.k) * static_cast<uint64_t>(c.d) * 4ULL <= 65536ULL);
    if (ukOk) {
        return EicTrySmall512Uk(c, launched);
    }
    if ((c.k & 1u) == 0u && c.outU == (c.k >> 1) && c.nodeShift > 0u && dPow2) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, c.d, c.outU, c.nodeShift, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_dup2(
            5u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    if (c.outU > 1u && c.outU < c.k && (c.k - c.outU) <= 24u && c.nodeShift > 0u && dPow2) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMeta(c.k, c.d, c.outU, c.nodeShift, 0u, 0u);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_fewdup(
            5u, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    return ACL_SUCCESS;
}

inline int32_t EicLaunchSmall512Ub(const EicHostCtx& c)
{
    if (c.k > 256u && c.singleWave >= 5u) {
        bool launched = false;
        const int32_t rc = EicTrySmall512UbFast(c, launched);
        if (launched) {
            return rc;
        }
    }
    uint32_t bn = 1u;
    uint32_t mode = 1u;
    if (c.k >= 256u && c.singleWave >= 5u) {
        bn = 5u;
        mode = (1u << 5) | 4u;
    } else if (c.k >= 64u && c.singleWave >= 2u) {
        bn = 2u;
        mode = (1u << 5) | 1u;
    }
    SmallPlan p{c.k, c.d, c.nodes, mode | c.hintFlags, c.outU, 0u};
    return EicToStatus(aclrtlaunch_edge_coalesce_small512_ub(
        bn, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline int32_t EicTrySmall512WideD256(const EicHostCtx& c, bool& launched)
{
    const bool wideD256Ok = (c.k > 256u) && (c.nodeShift > 0u) && (c.d == 256u) &&
                            (c.singleWave >= 10u) && EicIsAligned32(c.attr, c.outAttr);
    if (!wideD256Ok) {
        return ACL_SUCCESS;
    }
    if ((c.k & 1u) == 0u && c.outU == (c.k >> 1)) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, 256u, c.outU, c.nodeShift, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_wide_dup2(
            EicSelectWideD256Blocks(c.singleWave), c.stream,
            c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    if (c.outU > 1u) {
        launched = true;
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, 256u, c.outU, c.nodeShift, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small512_wide_d256(
            EicSelectWideD256Blocks(c.singleWave), c.stream,
            c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    return ACL_SUCCESS;
}

inline int32_t EicLaunchSmall512Wide(const EicHostCtx& c)
{
    bool launched = false;
    const int32_t fastRc = EicTrySmall512WideD256(c, launched);
    if (launched) {
        return fastRc;
    }
    const uint64_t attrBytes = static_cast<uint64_t>(c.k) * static_cast<uint64_t>(c.d) * 4ULL;
    const uint32_t invCores = (c.k >= 128u && c.singleWave >= 6u) ? 2u : 1u;
    const uint32_t maxAttr = (c.singleWave > invCores) ? (c.singleWave - invCores) : 1u;
    uint32_t blockNum = invCores + EicCalcAttrCores(attrBytes, c.k, 32u, maxAttr);
    blockNum = (blockNum > c.singleWave) ? c.singleWave : ((blockNum == 0u) ? 1u : blockNum);
    const uint32_t attrCores = (blockNum > invCores) ? (blockNum - invCores) : 1u;
    const uint32_t uSplit = (c.outU > 0u && (c.d << 2) >= 512u && blockNum > invCores)
        ? (((c.outU / attrCores) << 16) | (c.outU % attrCores)) : 0u;
    SmallPlan p{c.k, c.d, c.nodes, invCores | c.hintFlags, c.outU, uSplit};
    return EicToStatus(aclrtlaunch_edge_coalesce_small512_wide(
        blockNum, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline int32_t EicLaunchSmall512(const EicHostCtx& c)
{
    if (c.d == 0u) {
        return EicLaunchSmall512D0(c);
    }
    const uint64_t attrPlusZero = static_cast<uint64_t>(c.k + 1u) * static_cast<uint64_t>(c.d) * 4ULL;
    if ((c.d <= 8u || c.d == 16u || c.d == 32u) && attrPlusZero <= 65536ULL) {
        return EicLaunchSmall512Ub(c);
    }
    return EicLaunchSmall512Wide(c);
}

inline int32_t EicLaunchSmall2kD0(const EicHostCtx& c)
{
    uint32_t bn = 1u;
    uint32_t mode = 1u;
    if (c.k >= 1024u && c.singleWave >= 9u) {
        bn = 9u;
        mode = (1u << 4) | 8u;
    } else if (c.k >= 256u && c.singleWave >= 5u) {
        bn = 5u;
        mode = (1u << 4) | 4u;
    }
    SmallPlan p{c.k, 0u, c.nodes, mode | c.hintFlags, c.outU, 0u};
    return EicToStatus(aclrtlaunch_edge_coalesce_small2k_mc(
        bn, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline bool EicCanSmall2kDup2(const EicHostCtx& c)
{
    const bool keyOk = (c.nodeShift > 0u || c.nodes <= edge_tiling::KEY30_MAX_NODES);
    return (c.k > 1024u) && ((c.k & 1u) == 0u) && (c.outU == (c.k >> 1)) &&
           (c.d == 32u) && EicIsAligned32(c.attr, c.outAttr) && (c.singleWave >= 12u) && keyOk;
}

inline int32_t EicLaunchSmall2k(const EicHostCtx& c)
{
    if (c.d == 0u) {
        return EicLaunchSmall2kD0(c);
    }
    if (EicCanSmall2kDup2(c)) {
        const uint32_t bn2k = (c.singleWave >= 20u) ? 20u : ((c.singleWave >= 16u) ? 16u : 12u);
        const uint64_t m = edge_tiling::PackSmallMetaNodes(c.k, 32u, c.outU, c.nodeShift, c.nodes);
        return EicToStatus(aclrtlaunch_edge_coalesce_small2k_dup2(
            bn2k, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, m));
    }
    const uint64_t attrBytes = static_cast<uint64_t>(c.k) * static_cast<uint64_t>(c.d) * 4ULL;
    uint32_t invCores = 1u;
    uint32_t dedicatedMeta = (c.singleWave >= 3u) ? 1u : 0u;
    if (attrBytes >= 200000ULL && c.k >= 256u && c.singleWave >= 10u) {
        dedicatedMeta = 0u;
        invCores = 4u;
    } else if (c.k >= 256u && c.singleWave >= 8u) {
        dedicatedMeta = 1u;
        invCores = 4u;
    }
    const uint32_t usedMetaInv = dedicatedMeta + invCores;
    const uint32_t maxAttr = (c.singleWave > usedMetaInv) ? (c.singleWave - usedMetaInv) : 1u;
    uint32_t blockNum = usedMetaInv + EicCalcAttrCores(attrBytes, c.k, 64u, maxAttr);
    if ((blockNum == 8u || blockNum == 16u) && blockNum + 1u <= c.singleWave) {
        ++blockNum;
    }
    blockNum = (blockNum > c.singleWave) ? c.singleWave : ((blockNum == 0u) ? 1u : blockNum);
    SmallPlan p{c.k, c.d, c.nodes, ((dedicatedMeta << 4) | invCores) | c.hintFlags, c.outU, 0u};
    return EicToStatus(aclrtlaunch_edge_coalesce_small2k_mc(
        blockNum, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline int32_t EicLaunchSmall4k(const EicHostCtx& c)
{
    const uint64_t attrBytes = static_cast<uint64_t>(c.k) * static_cast<uint64_t>(c.d) * 4ULL;
    const bool fullUbAttr = (c.d > 0u) && ((c.d & 7u) == 0u) && (attrBytes <= 98304ULL);
    const uint32_t invCores = (c.singleWave >= 12u) ? 8u : ((c.singleWave >= 6u) ? 4u : 1u);
    const uint32_t maxAttr = (c.singleWave > invCores) ? (c.singleWave - invCores) : 1u;
    uint32_t blockNum = invCores + ((c.d == 0u) ? 0u : maxAttr);
    blockNum = (blockNum > c.singleWave) ? c.singleWave : ((blockNum == 0u) ? 1u : blockNum);
    SmallPlan p{c.k, c.d, c.nodes, (invCores << 1) | (fullUbAttr ? 1u : 0u), c.outU, 0u};
    return EicToStatus(aclrtlaunch_edge_coalesce_small4k_mc(
        blockNum, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, &p));
}

inline uint64_t EicBuildLargePlan(const EicHostCtx& c, uint32_t blockNum, LargePlan& p)
{
    const uint32_t logB = (c.k <= 131072u) ? 6u : ((c.k <= 524288u) ? 8u : 9u);
    const uint32_t histStride = ((1u << logB) > 256u) ? (1u << logB) : 256u;
    const uint32_t bits = (c.nodes > 1u) ? EicBitWidth(c.nodes - 1u) : 0u;
    const uint32_t origShift = (c.k <= 65536u) ? 10u : ((c.k <= 131072u) ? 11u : 12u);
    const uint32_t ob = (c.k <= 2097152u) ? ((c.k + (1u << origShift) - 1u) >> origShift) : 0u;
    uint32_t subCap = (c.k < edge_tiling::SUB_BUCKET_CAP) ? c.k : edge_tiling::SUB_BUCKET_CAP;
    subCap = (subCap + 63u) & ~63u;

    const uint64_t kBytes = (static_cast<uint64_t>(c.k) * 4ULL + 511ULL) & ~511ULL;
    const uint64_t grpBytes = (static_cast<uint64_t>(c.k + histStride) * 4ULL + 511ULL) & ~511ULL;
    const uint64_t subBytes = (static_cast<uint64_t>(blockNum) * static_cast<uint64_t>(subCap) * 12ULL + 511ULL) & ~511ULL;
    const uint64_t metaWords = static_cast<uint64_t>(blockNum) * (static_cast<uint64_t>(histStride) + 264ULL) +
                               static_cast<uint64_t>(histStride) * 8ULL + 64ULL;
    const uint64_t metaBytes = (metaWords * 4ULL + 511ULL) & ~511ULL;
    const uint64_t rankBytes = (c.k <= 2097152u) ? kBytes : 0ULL;

    p.k = c.k;
    p.d = c.d;
    p.nodes = c.nodes;
    p.shift = (bits > logB) ? (bits - logB) : 0u;
    p.subCap = subCap;
    const uint64_t effU = (c.outU > 0u) ? static_cast<uint64_t>(c.outU) : static_cast<uint64_t>(c.k);
    const uint64_t totalRw = (static_cast<uint64_t>(c.k) * (static_cast<uint64_t>(c.d) + 3ULL) +
                              effU * (static_cast<uint64_t>(c.d) + 2ULL)) * 4ULL;
    const uint32_t outNc = (totalRw > static_cast<uint64_t>((EicQueryL2Bytes() * 7LL) / 8LL)) ? (1u << 31) : 0u;
    p.metaPacked = logB | (origShift << 4) | (ob << 8) | outNc;
    p.offDst = kBytes;
    p.offIdx = kBytes * 2ULL;
    p.offGrp = kBytes * 3ULL;
    p.offSub = kBytes * 3ULL + grpBytes;
    p.offMeta = p.offSub + subBytes;
    p.offRank = p.offMeta + metaBytes;
    return p.offRank + rankBytes;
}

inline int32_t EicLaunchLarge(const EicHostCtx& c)
{
    const uint32_t blockNum = (c.singleWave == 0u) ? 1u : c.singleWave;
    LargePlan p{};
    const uint64_t totalWsBytes = EicBuildLargePlan(c, blockNum, p);
    void* workspace = nullptr;
    const aclError mret = aclrtMalloc(&workspace, totalWsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (mret != ACL_SUCCESS || !workspace) {
        return static_cast<int32_t>(mret != ACL_SUCCESS ? mret : ACL_ERROR_BAD_ALLOC);
    }
    const uint32_t rc = aclrtlaunch_edge_coalesce_large(
        blockNum, c.stream, c.src, c.dst, c.attr, c.outSrc, c.outDst, c.outAttr, c.inverse, workspace, &p);
    return EicFinishWorkspaceCall(c.stream, workspace, rc);
}

inline int32_t EicDispatchGeneral(EicHostCtx& c)
{
    EicPopulateHints(c);
    if (c.k <= edge_tiling::SMALL512_LIMIT) {
        return EicLaunchSmall512(c);
    }
    if (c.k <= edge_tiling::SMALL2K_LIMIT) {
        return EicLaunchSmall2k(c);
    }
    if (c.k <= edge_tiling::SMALL4K_LIMIT) {
        return EicLaunchSmall4k(c);
    }
    return EicLaunchLarge(c);
}

}  // namespace

extern "C" int32_t aclnnEdgeIndexCoalesce(
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    int64_t numEdges, int64_t outUniqueEdges, int64_t attrDim, int64_t numNodes,
    int64_t availableCoreNum, void* stream)
{
    const int32_t vret = EicValidateParams(
        src, dst, attr, outSrc, outDst, outAttr, inverse,
        numEdges, outUniqueEdges, attrDim, numNodes, availableCoreNum, stream);
    if (vret != ACL_SUCCESS || numEdges == 0) {
        return vret;
    }

    const uint32_t avail = static_cast<uint32_t>(availableCoreNum);
    EicHostCtx c{
        src, dst, attr, outSrc, outDst, outAttr, inverse, reinterpret_cast<aclrtStream>(stream),
        static_cast<uint32_t>(numEdges), static_cast<uint32_t>(outUniqueEdges),
        static_cast<uint32_t>(attrDim), static_cast<uint32_t>(numNodes),
        (avail > 20u) ? 20u : avail, 0u, 0u
    };
    if (c.k <= edge_tiling::TINY_LIMIT || (c.k <= 16u && c.d <= 4u)) {
        return EicLaunchTiny(c);
    }
    if (c.nodes == 1u && c.k <= edge_tiling::SMALL4K_LIMIT) {
        return EicLaunchSmallNodes1(c);
    }
    if (c.outU == 1u && c.k <= edge_tiling::SMALL4K_LIMIT) {
        return EicLaunchSmallOutU1(c);
    }
    if ((c.nodes == 1u || c.outU == 1u) && c.k > edge_tiling::SMALL4K_LIMIT && c.d <= 256u) {
        return EicLaunchLargeU1(c);
    }
    return EicDispatchGeneral(c);
}
