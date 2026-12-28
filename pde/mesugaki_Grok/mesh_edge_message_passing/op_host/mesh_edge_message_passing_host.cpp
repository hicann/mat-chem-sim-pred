/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mesh_edge_message_passing_host.h"
#include "mesh_edge_message_passing_tiling.h"

#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_mesh_tiny_scalar_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, TinyArgs* args);
uint32_t aclrtlaunch_mesh_tiny16_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, SmallArgs* args);
uint32_t aclrtlaunch_mesh_small16_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, SmallArgs* args);
uint32_t aclrtlaunch_mesh_small32_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, SmallArgs* args);
uint32_t aclrtlaunch_mesh_dest_vec_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, DestArgs* args);
uint32_t aclrtlaunch_mesh_small_n_vec_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* wsPart, MeshArgs* args);
uint32_t aclrtlaunch_mesh_small_n_vec16_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* wsPart, MeshArgs* args);
uint32_t aclrtlaunch_mesh_small_n_mix_n2d32_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* ws, MeshArgs* args);
uint32_t aclrtlaunch_mesh_small_n_mix_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* ws, MeshArgs* args);
uint32_t aclrtlaunch_mesh_cube_l2ring_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* ws, MeshArgs* args);
uint32_t aclrtlaunch_mesh_mix_cube_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* ei, void* ea, void* we, void* be,
    void* wn, void* bn, void* no, void* eo, void* ws, MeshArgs* args);
}

namespace {

struct MempHostBuffers {
    void* node;
    void* edgeIndex;
    void* edgeAttr;
    void* we;
    void* be;
    void* wn;
    void* bn;
    void* nodeOut;
    void* edgeOut;
};

struct MempHostCtx {
    int64_t N;
    int64_t E;
    int64_t dn;
    int64_t de;
    int64_t act;
    bool residual;
    int64_t availCores;
    int32_t dnp;
    int32_t dep;
    int64_t aivCores;
    aclrtStream stream;
};

inline int32_t MempToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline size_t MempAlign512(size_t bytes)
{
    return (bytes + 511u) & ~static_cast<size_t>(511u);
}

inline int64_t MempClampRange(int64_t val, int64_t lo, int64_t hi)
{
    if (val < lo) {
        val = lo;
    }
    if (val > hi) {
        val = hi;
    }
    return val;
}

inline int64_t MempClampCores(int64_t val, int64_t capA, int64_t capB)
{
    const int64_t cap = (capA < capB) ? capA : capB;
    return MempClampRange(val, 1, cap);
}

inline int32_t MempAllocWs(void** ws, size_t bytes)
{
    const aclError mret = aclrtMalloc(ws, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (mret != ACL_SUCCESS || !(*ws)) {
        return static_cast<int32_t>(mret != ACL_SUCCESS ? mret : ACL_ERROR_BAD_ALLOC);
    }
    return ACL_SUCCESS;
}

inline int32_t MempSyncFreeWs(aclrtStream stream, void* ws, uint32_t rc)
{
    const aclError sret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(ws);
    if (rc != 0u) {
        return static_cast<int32_t>(rc);
    }
    return sret == ACL_SUCCESS ? ACL_SUCCESS : static_cast<int32_t>(sret);
}

bool MempValidateDims(const MempHostCtx& c)
{
    if (!c.stream || c.availCores < 1 || c.act < 0 || c.act > 1) {
        return false;
    }
    if (c.N < 1 || c.N > 1048576 || c.E < 0 || c.E > 4194304) {
        return false;
    }
    if (c.dn < 1 || c.dn > 256 || c.de < 1 || c.de > 256) {
        return false;
    }
    return (c.E * (2 * c.dn + c.de) + c.N * (c.dn + c.de)) <= (1LL << 28);
}

bool MempValidatePointers(const MempHostBuffers& b, int64_t numEdges)
{
    if (!b.node || !b.wn || !b.bn || !b.nodeOut) {
        return false;
    }
    if (numEdges > 0 && (!b.edgeIndex || !b.edgeAttr || !b.we || !b.be || !b.edgeOut)) {
        return false;
    }
    return true;
}

int64_t MempPickSmallFixedCores(int64_t dn, int64_t N, int64_t availCores)
{
    int64_t rawK = (N + 3) / 4;
    if (dn == 16 && N <= 32 && N >= 16) {
        rawK = 4;
    } else if (dn == 32 && N >= 16) {
        rawK = (N + 1) / 2;
    }
    return MempClampCores(rawK, N, availCores);
}

bool MempTryLaunchSmallFixed(const MempHostBuffers& b, const MempHostCtx& c, int32_t& outStatus)
{
    const bool okDim = (c.dn == 16 && c.de == 16) || (c.dn == 32 && c.de == 32);
    if (!(c.E > 0 && c.N <= 64 && c.E <= 256 && okDim)) {
        return false;
    }
    if (c.dn == 16 && c.N <= 8 && c.E <= 32) {
        SmallArgs sargs{
            static_cast<int32_t>(c.N), static_cast<int32_t>(c.E),
            static_cast<int32_t>(c.act), c.residual ? 1 : 0, static_cast<int32_t>(c.N), 0};
        outStatus = MempToAclStatus(aclrtlaunch_mesh_tiny16_kernel(
            1u, c.stream, b.node, b.edgeIndex, b.edgeAttr, b.we, b.be,
            b.wn, b.bn, b.nodeOut, b.edgeOut, &sargs));
        return true;
    }
    const int64_t kRaw = MempPickSmallFixedCores(c.dn, c.N, c.availCores);
    const int64_t k = kRaw > 0 ? kRaw : 1;
    SmallArgs sargs{
        static_cast<int32_t>(c.N), static_cast<int32_t>(c.E),
        static_cast<int32_t>(c.act), c.residual ? 1 : 0,
        static_cast<int32_t>(c.N / k), static_cast<int32_t>(c.N % k)};
    const uint32_t rc = (c.dn == 16)
        ? aclrtlaunch_mesh_small16_kernel(
            static_cast<uint32_t>(k), c.stream, b.node, b.edgeIndex, b.edgeAttr,
            b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, &sargs)
        : aclrtlaunch_mesh_small32_kernel(
            static_cast<uint32_t>(k), c.stream, b.node, b.edgeIndex, b.edgeAttr,
            b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, &sargs);
    outStatus = MempToAclStatus(rc);
    return true;
}

bool MempCanUseDestVec(const MempHostCtx& c)
{
    if (!(c.E > 0 && c.dn <= 64 && c.de <= 64 && c.N <= 128 && c.E <= 512)) {
        return false;
    }
    if (c.E > 8 * c.N || c.N * c.dnp > 8192) {
        return false;
    }
    const bool okE = ((c.de & 7) == 0) || ((2 * c.dn + c.de) * c.de <= 4096);
    const bool okN = ((c.dn & 7) == 0) || ((c.dn + c.de) * c.dn <= 4096);
    return okE && okN;
}

bool MempTryLaunchDestVec(const MempHostBuffers& b, const MempHostCtx& c, int32_t& outStatus)
{
    if (!MempCanUseDestVec(c)) {
        return false;
    }
    const int64_t nodeOutBytes = c.N * c.dn * 4;
    const int64_t rawK = (c.N >= 32 && c.E >= 128) ? ((c.N + 1) / 2) : (nodeOutBytes / 512);
    const int64_t cap1d = (c.availCores < 24) ? c.availCores : 24;
    int64_t k = MempClampCores(rawK, c.N, cap1d);
    if (k == 3) {
        k = 2;
    }
    const int64_t cnMax = (c.N + k - 1) / k;
    if (!(cnMax <= 128 && cnMax * c.dep <= 2048 && cnMax * c.dnp <= 2048)) {
        return false;
    }
    DestArgs dargs{
        static_cast<int32_t>(c.N), static_cast<int32_t>(c.E),
        static_cast<int32_t>(c.dn), static_cast<int32_t>(c.de),
        static_cast<int32_t>(c.act), c.residual ? 1 : 0,
        static_cast<int32_t>(c.N / k), static_cast<int32_t>(c.N % k)};
    outStatus = MempToAclStatus(aclrtlaunch_mesh_dest_vec_kernel(
        static_cast<uint32_t>(k), c.stream, b.node, b.edgeIndex, b.edgeAttr,
        b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, &dargs));
    return true;
}

int32_t MempLaunchSmallNVec16(
    const MempHostBuffers& b, const MempHostCtx& c, MeshArgs& args, size_t sliceBytes)
{
    const int64_t kCap = (c.E <= 2048) ? 32 : 48;
    const int64_t capByE = (c.E / 32 < 1) ? 1 : (c.E / 32);
    const int64_t kRaw = MempClampCores(c.aivCores, capByE, kCap);
    const int64_t k = (kRaw > 0) ? kRaw : 1;
    void* ws = nullptr;
    const int32_t allocRet = MempAllocWs(&ws, static_cast<size_t>(k) * sliceBytes);
    if (allocRet != ACL_SUCCESS) {
        return allocRet;
    }
    args.eBase = static_cast<int32_t>(c.E / k);
    args.eRem = static_cast<int32_t>(c.E % k);
    const uint32_t rc = aclrtlaunch_mesh_small_n_vec16_kernel(
        static_cast<uint32_t>(k), c.stream, b.node, b.edgeIndex, b.edgeAttr,
        b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, ws, &args);
    return MempSyncFreeWs(c.stream, ws, rc);
}

int32_t MempLaunchSmallNVec(
    const MempHostBuffers& b, const MempHostCtx& c, MeshArgs& args, size_t sliceBytes)
{
    const int64_t capByE = (c.E / 64 < 1) ? 1 : (c.E / 64);
    const int64_t kRaw = MempClampCores(c.aivCores, capByE, 32);
    const int64_t k = (kRaw > 0) ? kRaw : 1;
    void* ws = nullptr;
    const int32_t allocRet = MempAllocWs(&ws, static_cast<size_t>(k) * sliceBytes * 2u);
    if (allocRet != ACL_SUCCESS) {
        return allocRet;
    }
    args.maxChunkN = static_cast<int32_t>(((c.E + k - 1) / k + 7) & ~7LL);
    args.nBase = static_cast<int32_t>(c.N / k);
    args.nRem = static_cast<int32_t>(c.N % k);
    args.eBase = static_cast<int32_t>(c.E / k);
    args.eRem = static_cast<int32_t>(c.E % k);
    const uint32_t rc = aclrtlaunch_mesh_small_n_vec_kernel(
        static_cast<uint32_t>(k), c.stream, b.node, b.edgeIndex, b.edgeAttr,
        b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, ws, &args);
    return MempSyncFreeWs(c.stream, ws, rc);
}

bool MempIsFastN2D32(const MempHostBuffers& b, const MempHostCtx& c, int64_t aicChunk, int64_t nAivs)
{
    if (!(c.N == 2 && c.act == 0 && c.dn == 32 && c.de == 32)) {
        return false;
    }
    if (aicChunk > 512 || nAivs > 64) {
        return false;
    }
    const uint64_t ptrOr = reinterpret_cast<uint64_t>(b.node) | reinterpret_cast<uint64_t>(b.we) |
                           reinterpret_cast<uint64_t>(b.wn) | reinterpret_cast<uint64_t>(b.be) |
                           reinterpret_cast<uint64_t>(b.bn) | reinterpret_cast<uint64_t>(b.nodeOut) |
                           reinterpret_cast<uint64_t>(b.edgeOut);
    return (ptrOr & 31ULL) == 0ULL;
}

int32_t MempLaunchSmallNMix(
    const MempHostBuffers& b, const MempHostCtx& c, MeshArgs& args, size_t sliceBytes)
{
    const int64_t capByE = (c.E / 128 < 1) ? 1 : (c.E / 128);
    const int64_t useBlocksRaw = MempClampCores(c.availCores, capByE, 32);
    const int64_t useBlocks = (useBlocksRaw > 0) ? useBlocksRaw : 1;
    const int64_t nAivs = useBlocks * 2;
    const int64_t aicChunk = ((c.E + useBlocks - 1) / useBlocks + 15) & ~15LL;
    args.maxChunkN = static_cast<int32_t>(aicChunk);
    args.nBase = static_cast<int32_t>(c.N / nAivs);
    args.nRem = static_cast<int32_t>(c.N % nAivs);
    args.eBase = static_cast<int32_t>(c.E / useBlocks);
    args.eRem = static_cast<int32_t>(c.E % useBlocks);

    const bool fastN2D32 = MempIsFastN2D32(b, c, aicChunk, nAivs);
    size_t ringOff = 0u;
    size_t statOff = 0u;
    size_t totBytes = 0u;
    if (fastN2D32) {
        const size_t p1Bytes = MempAlign512(static_cast<size_t>(nAivs) * 256u);
        ringOff = p1Bytes * 2u;
        statOff = MempAlign512(ringOff + static_cast<size_t>(useBlocks) * 4u * 128u * 32u * 4u);
        totBytes = statOff + 2048u;
        args.pDstOff512 = static_cast<uint32_t>(p1Bytes >> 9);
    } else {
        ringOff = MempAlign512(static_cast<size_t>(nAivs) * sliceBytes * 2u);
        statOff = MempAlign512(ringOff + static_cast<size_t>(useBlocks) * 4u * 128u * static_cast<size_t>(c.dep) * 4u);
        totBytes = statOff + 512u;
    }
    void* ws = nullptr;
    const int32_t allocRet = MempAllocWs(&ws, totBytes);
    if (allocRet != ACL_SUCCESS) {
        return allocRet;
    }
    args.csrOff512 = static_cast<uint32_t>(ringOff >> 9);
    args.aggOff512 = static_cast<uint32_t>(statOff >> 9);
    const uint32_t rc = fastN2D32
        ? aclrtlaunch_mesh_small_n_mix_n2d32_kernel(
            static_cast<uint32_t>(useBlocks), c.stream, b.node, b.edgeIndex, b.edgeAttr,
            b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, ws, &args)
        : aclrtlaunch_mesh_small_n_mix_kernel(
            static_cast<uint32_t>(useBlocks), c.stream, b.node, b.edgeIndex, b.edgeAttr,
            b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, ws, &args);
    return MempSyncFreeWs(c.stream, ws, rc);
}

bool MempTryLaunchSmallN(
    const MempHostBuffers& b, const MempHostCtx& c, MeshArgs& args, int32_t& outStatus)
{
    if (!(c.E >= 512 && c.N <= 64 && c.dn <= 64 && c.de <= 64)) {
        return false;
    }
    if (c.N * c.dep > 4096 || c.N * c.dnp > 4096) {
        return false;
    }
    const size_t sliceBytes = MempAlign512(static_cast<size_t>(c.N) * static_cast<size_t>(c.dep) * 4u);
    args.pDstOff512 = static_cast<uint32_t>(sliceBytes >> 9);
    const int64_t edgeFlops = c.E * c.de * c.de;
    if (c.dn == 16 && c.de == 16 && c.N >= 8 && c.E <= 4096 && c.E <= 256 * c.N) {
        outStatus = MempLaunchSmallNVec16(b, c, args, sliceBytes);
    } else if (edgeFlops <= 1048576LL) {
        outStatus = MempLaunchSmallNVec(b, c, args, sliceBytes);
    } else {
        outStatus = MempLaunchSmallNMix(b, c, args, sliceBytes);
    }
    return true;
}

bool MempTryLaunchL2RingCube(
    const MempHostBuffers& b, const MempHostCtx& c, int64_t blocks, MeshArgs& args, int32_t& outStatus)
{
    const bool eligible = (c.E > 0 && c.act == 0 && c.dn <= 64 && c.de <= 64) &&
                          (((c.dn | c.de) & 7) == 0) &&
                          (c.N > 128 && c.E <= 262144 && c.E <= 16 * c.N);
    if (!eligible || blocks <= 0) {
        return false;
    }
    const int64_t safeBlocks = (blocks > 0) ? blocks : 1;
    args.nBase = static_cast<int32_t>(c.N / safeBlocks);
    args.nRem = static_cast<int32_t>(c.N % safeBlocks);
    args.eBase = static_cast<int32_t>(c.E / safeBlocks);
    args.eRem = static_cast<int32_t>(c.E % safeBlocks);
    const int64_t ringStride = (c.dn >= c.de) ? c.dn : c.de;
    args.pSrcStride = static_cast<int32_t>(ringStride);
    const size_t pSrcBytes = MempAlign512(static_cast<size_t>(c.N) * static_cast<size_t>(c.de) * 4u);
    const size_t ringBytes = MempAlign512(
        static_cast<size_t>(blocks) * 2u * 128u * static_cast<size_t>(ringStride) * 4u);
    const size_t pDstOff = pSrcBytes;
    const size_t aggOff = pDstOff + pSrcBytes;
    const size_t ringOff = aggOff + pSrcBytes;
    const size_t flagOff = ringOff + ringBytes;
    void* ws = nullptr;
    const int32_t allocRet = MempAllocWs(&ws, flagOff + 32768u);
    if (allocRet != ACL_SUCCESS) {
        outStatus = allocRet;
        return true;
    }
    args.pDstOff512 = static_cast<uint32_t>(pDstOff >> 9);
    args.aggOff512 = static_cast<uint32_t>(aggOff >> 9);
    args.csrOff512 = static_cast<uint32_t>(ringOff >> 9);
    args.csrBlkNodes = static_cast<uint32_t>(flagOff >> 9);
    const uint32_t rc = aclrtlaunch_mesh_cube_l2ring_kernel(
        static_cast<uint32_t>(blocks), c.stream, b.node, b.edgeIndex, b.edgeAttr,
        b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, ws, &args);
    outStatus = MempSyncFreeWs(c.stream, ws, rc);
    return true;
}

size_t MempComputeMixCubeWsBytes(
    const MempHostCtx& c, int64_t blocks, int32_t numBlks,
    bool pSrcIsNodeOut, bool useHugeCsr, bool useSelFlag, MeshArgs& args)
{
    const size_t nodeDeAligned = (c.E > 0)
        ? MempAlign512(static_cast<size_t>(c.N) * static_cast<size_t>(c.de) * 4u)
        : 0u;
    size_t off = pSrcIsNodeOut ? 0u : nodeDeAligned;
    args.pDstOff512 = static_cast<uint32_t>(off >> 9);
    off += nodeDeAligned;
    args.aggOff512 = static_cast<uint32_t>(off >> 9);
    off += nodeDeAligned;
    args.csrOff512 = static_cast<uint32_t>(off >> 9);
    if (c.E > 0 && useHugeCsr) {
        const size_t cells = static_cast<size_t>(blocks * 2) * static_cast<size_t>(numBlks) +
                             static_cast<size_t>(numBlks + 1) + static_cast<size_t>(2 * c.E) + 128u;
        off += MempAlign512(cells * 4u);
    } else if (c.E > 0) {
        const size_t flagBytes = 512u + (useSelFlag ? (static_cast<size_t>(c.N + c.E) * 32u) : 0u);
        off += MempAlign512(flagBytes);
    }
    return off;
}

void MempComputeCsrBlockGrid(
    const MempHostCtx& c, int64_t maxChunkN, bool useHugeCsr, int32_t& blkNodes, int32_t& numBlks)
{
    const int32_t rawBlk = (maxChunkN > 256) ? 256 : static_cast<int32_t>(maxChunkN);
    const int32_t curBlk = (rawBlk > 0) ? rawBlk : 1;
    blkNodes = curBlk;
    numBlks = static_cast<int32_t>((c.N + curBlk - 1) / curBlk);
    if (useHugeCsr && numBlks > 640) {
        const int32_t hugeBlk = static_cast<int32_t>((c.N + 639) / 640);
        const int32_t nextBlk = (hugeBlk > 0) ? hugeBlk : 1;
        blkNodes = nextBlk;
        numBlks = static_cast<int32_t>((c.N + nextBlk - 1) / nextBlk);
    }
}

int32_t MempPackMixCubeModeFlags(bool useHugeCsr, bool pSrcIsNodeOut, bool useFusedDest, bool useSelFlag)
{
    int32_t flags = useHugeCsr ? 1 : 0;
    flags |= pSrcIsNodeOut ? 2 : 0;
    flags |= useFusedDest ? 4 : 0;
    flags |= useSelFlag ? 8 : 0;
    return flags;
}

size_t MempConfigureMixCubeLayout(const MempHostCtx& c, int64_t blocks, MeshArgs& args)
{
    const int64_t safeBlocks = blocks > 0 ? blocks : 1;
    const int64_t safeDep = c.dep > 0 ? c.dep : 1;
    const int64_t maxChunkNRaw = MempClampRange(24576 / safeDep, 1, 512);
    const int64_t maxChunkN = (maxChunkNRaw > 0) ? maxChunkNRaw : 1;
    const int64_t nodesPerAiv = ((c.N + safeBlocks - 1) / safeBlocks + 1) / 2;
    const bool useHugeCsr = (c.E > 32768) && (((nodesPerAiv + maxChunkN - 1) / maxChunkN) > 4);
    const bool useFusedDest = (c.E > 0) && (!useHugeCsr) && (c.E <= 131072) && (c.dep <= 128) &&
                              ((c.de & 7) == 0) && (nodesPerAiv * c.dep <= 14336);
    int32_t blkNodes = 0;
    int32_t numBlks = 0;
    MempComputeCsrBlockGrid(c, maxChunkN, useHugeCsr, blkNodes, numBlks);
    const bool pSrcIsNodeOut = (c.dn >= c.de) && (!useFusedDest);
    const bool useSelFlag = (c.E > 0 && useFusedDest && c.dn <= 64 && c.de <= 64 && c.N <= 2048 && c.E <= 2048);
    args.pSrcStride = static_cast<int32_t>(pSrcIsNodeOut ? c.dn : c.de);
    args.modeFlags = MempPackMixCubeModeFlags(useHugeCsr, pSrcIsNodeOut, useFusedDest, useSelFlag);
    args.nBase = static_cast<int32_t>(c.N / safeBlocks);
    args.nRem = static_cast<int32_t>(c.N % safeBlocks);
    args.eBase = static_cast<int32_t>(c.E / safeBlocks);
    args.eRem = static_cast<int32_t>(c.E % safeBlocks);
    args.maxChunkN = static_cast<int32_t>(maxChunkN);
    args.csrBlkNodes = blkNodes;
    args.csrNumBlks = numBlks;
    return MempComputeMixCubeWsBytes(c, blocks, numBlks, pSrcIsNodeOut, useHugeCsr, useSelFlag, args);
}

int32_t MempLaunchMixCube(const MempHostBuffers& b, const MempHostCtx& c, int64_t blocks, MeshArgs& args)
{
    const size_t scratchBytes = MempConfigureMixCubeLayout(c, blocks, args);
    void* scratch = nullptr;
    if (scratchBytes > 0u) {
        const int32_t allocRet = MempAllocWs(&scratch, scratchBytes);
        if (allocRet != ACL_SUCCESS) {
            return allocRet;
        }
    }
    const uint32_t rc = aclrtlaunch_mesh_mix_cube_kernel(
        static_cast<uint32_t>(blocks), c.stream, b.node, b.edgeIndex, b.edgeAttr,
        b.we, b.be, b.wn, b.bn, b.nodeOut, b.edgeOut, scratch, &args);
    if (scratch != nullptr) {
        return MempSyncFreeWs(c.stream, scratch, rc);
    }
    return MempToAclStatus(rc);
}

bool MempTryLaunchTinyScalar(const MempHostBuffers& b, const MempHostCtx& c, int32_t& outStatus)
{
    if (!(c.E > 0 && c.N <= 4 && c.E <= 4 && c.dn <= 4 && c.de <= 4)) {
        return false;
    }
    TinyArgs targs{
        static_cast<int32_t>(c.N), static_cast<int32_t>(c.E),
        static_cast<int32_t>(c.dn), static_cast<int32_t>(c.de),
        static_cast<int32_t>(c.act), c.residual ? 1 : 0};
    outStatus = MempToAclStatus(aclrtlaunch_mesh_tiny_scalar_kernel(
        1u, c.stream, b.node, b.edgeIndex, b.edgeAttr, b.we, b.be,
        b.wn, b.bn, b.nodeOut, b.edgeOut, &targs));
    return true;
}

MeshArgs MempMakeBaseArgs(const MempHostCtx& c)
{
    MeshArgs args{};
    args.N = static_cast<int32_t>(c.N);
    args.E = static_cast<int32_t>(c.E);
    args.dn = static_cast<int32_t>(c.dn);
    args.de = static_cast<int32_t>(c.de);
    args.act = static_cast<int32_t>(c.act);
    args.residual = c.residual ? 1 : 0;
    args.pSrcStride = static_cast<int32_t>(c.dn >= c.de ? c.dn : c.de);
    return args;
}

}  // namespace

extern "C" int32_t aclnnMeshEdgeMessagePassing(
    void* node, void* edgeIndex, void* edgeAttr,
    void* we, void* be, void* wn, void* bn,
    void* nodeOut, void* edgeOut,
    int64_t numNodes, int64_t numEdges, int64_t dn, int64_t de,
    int64_t act, bool residual,
    int64_t availableCoreNum, void* stream)
{
    const MempHostBuffers bufs{node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut};
    const MempHostCtx ctx{
        numNodes, numEdges, dn, de, act, residual, availableCoreNum,
        static_cast<int32_t>((dn + 7) & ~7), static_cast<int32_t>((de + 7) & ~7),
        (availableCoreNum > 1) ? (availableCoreNum * 2) : 1,
        reinterpret_cast<aclrtStream>(stream)};
    if (!MempValidateDims(ctx) || !MempValidatePointers(bufs, ctx.E)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t status = ACL_SUCCESS;
    if (MempTryLaunchTinyScalar(bufs, ctx, status) ||
        MempTryLaunchSmallFixed(bufs, ctx, status) ||
        MempTryLaunchDestVec(bufs, ctx, status)) {
        return status;
    }
    MeshArgs args = MempMakeBaseArgs(ctx);
    if (MempTryLaunchSmallN(bufs, ctx, args, status)) {
        return status;
    }
    const int64_t workEst = (ctx.N > ctx.E) ? ctx.N : ctx.E;
    const int64_t minBlocks = ((workEst + 31) / 32 < 1) ? 1 : ((workEst + 31) / 32);
    const int64_t blocks = MempClampRange(ctx.availCores, 1, minBlocks);
    if (MempTryLaunchL2RingCube(bufs, ctx, blocks, args, status)) {
        return status;
    }
    return MempLaunchMixCube(bufs, ctx, blocks, args);
}
