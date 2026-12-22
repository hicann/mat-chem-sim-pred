/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_SC_BWD_PREPARE_KERNEL_TILING_H_
#define MACE_SC_BWD_PREPARE_KERNEL_TILING_H_
#include <cstdint>
struct MaceScBwdPrepareKernelTiling
{
    uint32_t blockNum;
    uint32_t nTotal;
    uint32_t mTotal;
    uint32_t pSize;
    uint32_t pPad;
    uint32_t p2Size;
    uint32_t p2Pad;
};
#endif  // MACE_SC_BWD_PREPARE_KERNEL_TILING_H_
