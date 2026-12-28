/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <iostream>

#include "acl/acl.h"
#include "sliding_window_gather_host.h"

namespace {

struct SwgTestCase {
    const char* label;
    bool hasX;
    bool hasOut;
    bool hasIdx;
    bool hasStream;
    int64_t steps;
    int64_t channels;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    int64_t cores;
};

int SwgTestRunInvalidCase(const SwgTestCase& tc, void* validPtr)
{
    const int32_t rc = aclnnSlidingWindowGather(
        tc.hasX ? validPtr : nullptr, tc.hasOut ? validPtr : nullptr, tc.hasIdx ? validPtr : nullptr,
        tc.steps, tc.channels, tc.win, tc.stride, tc.dilation, tc.cores, tc.hasStream ? validPtr : nullptr);
    if (rc != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "SwgTest FAIL " << tc.label << ": status=" << rc << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int swgSentinel = 0;
    const SwgTestCase kInvalidCases[] = {
        {"null_stream",  true,  true,  true,  false, 64,      4,   16,  8, 1,  20},
        {"null_x",       false, true,  true,  true,  64,      4,   16,  8, 1,  20},
        {"null_out",     true,  false, true,  true,  64,      4,   16,  8, 1,  20},
        {"null_idx",     true,  true,  false, true,  64,      4,   16,  8, 1,  20},
        {"neg_n",        true,  true,  true,  true,  -1,      4,   16,  8, 1,  20},
        {"c_zero",       true,  true,  true,  true,  64,      0,   16,  8, 1,  20},
        {"c_hi",         true,  true,  true,  true,  64,      257, 16,  8, 1,  20},
        {"win_zero",     true,  true,  true,  true,  64,      4,   0,   8, 1,  20},
        {"win_hi",       true,  true,  true,  true,  64,      4,   8193,8, 1,  20},
        {"stride_zero",  true,  true,  true,  true,  64,      4,   16,  0, 1,  20},
        {"dil_gt_win",   true,  true,  true,  true,  64,      4,   4,   2, 5,  20},
        {"dil_hi",       true,  true,  true,  true,  64,      4,   128, 2, 65, 20},
        {"cores_zero",   true,  true,  true,  true,  64,      4,   16,  8, 1,  0},
        {"out_overflow", true,  true,  true,  true,  1000000, 256, 512, 1, 1,  20},
    };
    int swgFailures = 0;
    for (const SwgTestCase& tc : kInvalidCases) {
        swgFailures += SwgTestRunInvalidCase(tc, &swgSentinel);
    }
    if (swgFailures != 0) {
        return 1;
    }
    std::cout << "sliding_window_gather host UT passed." << std::endl;
    return 0;
}
