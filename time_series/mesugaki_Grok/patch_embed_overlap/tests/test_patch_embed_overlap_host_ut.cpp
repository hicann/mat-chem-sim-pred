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
#include <iostream>

#include "acl/acl.h"
#include "patch_embed_overlap_host.h"

namespace {

struct PeoTestInvalidCase {
    const char* tag;
    bool useX;
    bool useZ;
    bool useMask;
    bool useStream;
    int64_t b;
    int64_t c;
    int64_t l;
    int64_t d;
    int64_t s;
    const char* pad;
    int64_t cores;
};

int PeoTestCheckInvalid(const PeoTestInvalidCase& tc, void* validPtr)
{
    const int32_t rc = aclnnPatchEmbedOverlap(
        tc.useX ? validPtr : nullptr, tc.useZ ? validPtr : nullptr, tc.useMask ? validPtr : nullptr,
        tc.b, tc.c, tc.l, tc.d, tc.s, tc.pad, tc.cores, tc.useStream ? validPtr : nullptr);
    if (rc != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "PEO UT FAIL " << tc.tag << ": got=" << rc << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int peoSentinel = 0;
    const PeoTestInvalidCase kPeoCases[] = {
        {"null_x",      false, true,  true,  true,  2,    4,  32,   16,  8, "zero",    20},
        {"null_z",      true,  false, true,  true,  2,    4,  32,   16,  8, "zero",    20},
        {"null_mask",   true,  true,  false, true,  2,    4,  32,   16,  8, "zero",    20},
        {"null_stream", true,  true,  true,  false, 2,    4,  32,   16,  8, "zero",    20},
        {"b_zero",      true,  true,  true,  true,  0,    4,  32,   16,  8, "zero",    20},
        {"b_hi",        true,  true,  true,  true,  4097, 4,  32,   16,  8, "zero",    20},
        {"c_hi",        true,  true,  true,  true,  2,    65, 32,   16,  8, "zero",    20},
        {"l_hi",        true,  true,  true,  true,  2,    4,  4097, 16,  8, "zero",    20},
        {"d_lo",        true,  true,  true,  true,  2,    4,  32,   1,   1, "zero",    20},
        {"d_hi",        true,  true,  true,  true,  2,    4,  32,   513, 8, "zero",    20},
        {"s_gt_d",      true,  true,  true,  true,  2,    4,  32,   16, 17, "zero",    20},
        {"bad_pad",     true,  true,  true,  true,  2,    4,  32,   16,  8, "reflect", 20},
        {"cores_zero",  true,  true,  true,  true,  2,    4,  32,   16,  8, "zero",    0},
        {"overflow",    true,  true,  true,  true,  4096, 64, 4096, 512, 1, "zero",    20},
    };
    int peoFails = 0;
    for (const auto& tc : kPeoCases) {
        peoFails += PeoTestCheckInvalid(tc, &peoSentinel);
    }
    if (peoFails != 0) {
        return 1;
    }
    std::cout << "patch_embed_overlap host UT passed." << std::endl;
    return 0;
}
