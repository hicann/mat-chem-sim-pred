/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "bucket_pack_mask_host.h"

namespace {

int gBpUtFails = 0;

void BpUtExpect(bool cond, const char* msg)
{
    if (!cond) {
        std::fprintf(stderr, "UT FAIL: %s\n", msg);
        ++gBpUtFails;
    }
}

void TestPadBitEncoding()
{
    const uint32_t zeroF32 = qiji_bp_host::BpPackPadBits(0.0f, false);
    const uint32_t negF32 = qiji_bp_host::BpPackPadBits(-1.5f, false);
    const uint32_t oneF16 = qiji_bp_host::BpPackPadBits(1.0f, true);
    const uint32_t negF16 = qiji_bp_host::BpPackPadBits(-1.5f, true);
    BpUtExpect(zeroF32 == 0x00000000u, "f32 zero bits");
    BpUtExpect(negF32 == 0xBFC00000u, "f32 -1.5 bits");
    BpUtExpect(oneF16 == 0x3C003C00u, "f16 1.0 packed bits");
    BpUtExpect(negF16 == 0xBE00BE00u, "f16 -1.5 packed bits");
}

void TestInvalidArgsRejected()
{
    uint64_t ws = 0;
    qiji_bp_host::BpDispatchTiling tiling = {};
    BpUtExpect(
        qiji_bp_host::aclnnBucketPackMaskGetWorkspaceSize(nullptr, &ws, &tiling) != ACL_SUCCESS,
        "null args rejected");

    alignas(64) uint8_t dummy[256] = {};
    const int64_t dSeqs[2] = {4, 2};
    const int64_t dOff[1] = {3};
    const int64_t dPacked[3] = {1, 4, 2};
    const int64_t dMask[2] = {1, 4};
    const int64_t dInv[1] = {2};
    const int64_t dCaps[1] = {1};
    const int64_t bounds[1] = {4};

    qiji_bp_host::BpLaunchArgs bad = {};
    bad.seqs = dummy;
    bad.offsets = dummy;
    bad.packed = dummy;
    bad.mask = dummy;
    bad.inverse = dummy;
    bad.caps = dummy;
    bad.seqsSpec = {dSeqs, 1, 0};
    bad.offsetsSpec = {dOff, 1, 5};
    bad.packedSpec = {dPacked, 3, 0};
    bad.maskSpec = {dMask, 2, 3};
    bad.inverseSpec = {dInv, 1, 5};
    bad.capsSpec = {dCaps, 1, 5};
    bad.boundaries = bounds;
    bad.boundariesLen = 1;
    bad.availableCoreNum = 8;
    BpUtExpect(
        qiji_bp_host::aclnnBucketPackMaskGetWorkspaceSize(&bad, &ws, &tiling) != ACL_SUCCESS,
        "bad rank rejected");
}

void TestZeroAndCompactRoutes()
{
    alignas(64) uint8_t sBuf[512] = {};
    alignas(64) uint8_t oBuf[64] = {};
    alignas(64) uint8_t pBuf[512] = {};
    alignas(64) uint8_t mBuf[64] = {};
    alignas(64) uint8_t iBuf[64] = {};
    alignas(64) uint8_t cBuf[64] = {};
    const int64_t bounds[2] = {4, 8};

    const int64_t dSeqsZ[2] = {0, 2};
    const int64_t dOffZ[1] = {4};
    const int64_t dPackZ[3] = {0, 0, 2};
    const int64_t dMaskZ[2] = {0, 0};
    const int64_t dInvZ[1] = {3};
    const int64_t dCapZ[1] = {0};

    qiji_bp_host::BpLaunchArgs zArgs = {};
    zArgs.seqs = sBuf;
    zArgs.offsets = oBuf;
    zArgs.packed = pBuf;
    zArgs.mask = mBuf;
    zArgs.inverse = iBuf;
    zArgs.caps = cBuf;
    zArgs.seqsSpec = {dSeqsZ, 2, 0};
    zArgs.offsetsSpec = {dOffZ, 1, 5};
    zArgs.packedSpec = {dPackZ, 3, 0};
    zArgs.maskSpec = {dMaskZ, 2, 3};
    zArgs.inverseSpec = {dInvZ, 1, 5};
    zArgs.capsSpec = {dCapZ, 1, 5};
    zArgs.boundaries = bounds;
    zArgs.boundariesLen = 2;
    zArgs.availableCoreNum = 40;

    uint64_t ws = 0;
    qiji_bp_host::BpDispatchTiling t = {};
    BpUtExpect(
        qiji_bp_host::aclnnBucketPackMaskGetWorkspaceSize(&zArgs, &ws, &t) == ACL_SUCCESS,
        "zero route tiling succeeds");
    BpUtExpect(
        t.routeId == static_cast<int32_t>(qiji_bp_host::BpHostRoute::kBpHostZeroTiny),
        "zero route classified as kBpHostZeroTiny");
    BpUtExpect(ws >= sizeof(qiji_bp_host::BpDispatchTiling), "workspace size valid");
}

void TestDualRouteClassification()
{
    alignas(64) uint8_t sBuf[256] = {};
    alignas(64) uint8_t oBuf[64] = {};
    alignas(64) uint8_t pBuf[256] = {};
    alignas(64) uint8_t mBuf[64] = {};
    alignas(64) uint8_t iBuf[64] = {};
    alignas(64) uint8_t cBuf[64] = {};
    const int64_t bounds[2] = {4, 8};

    const int64_t dSeqs[2] = {16, 1};
    const int64_t dOff[1] = {5};
    const int64_t dPack[3] = {2, 13, 1};
    const int64_t dMask[2] = {2, 13};
    const int64_t dInv[1] = {4};
    const int64_t dCap[1] = {2};

    qiji_bp_host::BpLaunchArgs args = {};
    args.seqs = sBuf;
    args.offsets = oBuf;
    args.packed = pBuf;
    args.mask = mBuf;
    args.inverse = iBuf;
    args.caps = cBuf;
    args.seqsSpec = {dSeqs, 2, 0};
    args.offsetsSpec = {dOff, 1, 5};
    args.packedSpec = {dPack, 3, 0};
    args.maskSpec = {dMask, 2, 3};
    args.inverseSpec = {dInv, 1, 5};
    args.capsSpec = {dCap, 1, 5};
    args.boundaries = bounds;
    args.boundariesLen = 2;
    args.padValue = -1.5f;
    args.availableCoreNum = 40;

    uint64_t ws = 0;
    qiji_bp_host::BpDispatchTiling t = {};
    BpUtExpect(
        qiji_bp_host::aclnnBucketPackMaskGetWorkspaceSize(&args, &ws, &t) == ACL_SUCCESS,
        "dual route tiling succeeds");
    BpUtExpect(
        t.routeId == static_cast<int32_t>(qiji_bp_host::BpHostRoute::kBpHostDualU32),
        "dual route classified as kBpHostDualU32");
    BpUtExpect(t.blockDim == 2u, "dual route uses 2 AIV workers");
}

}

int main()
{
    TestPadBitEncoding();
    TestInvalidArgsRejected();
    TestZeroAndCompactRoutes();
    TestDualRouteClassification();
    if (gBpUtFails != 0) {
        std::fprintf(stderr, "UT FAILED with %d error(s)\n", gBpUtFails);
        return 1;
    }
    std::puts("PASS: ut_bucket_pack_mask all checks passed");
    return 0;
}
