/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_SC_SPARSE_CG_DEVICE_UTILS_H_
#define MACE_SC_SPARSE_CG_DEVICE_UTILS_H_

#include "kernel_operator.h"
#include "mace_sc_sparse_cg_tiling.h"

namespace mace_sc_sparse_cg
{
using namespace AscendC;

template <HardEvent EVT>
__aicore__ inline void ScgSync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVT));
    SetFlag<EVT>(id);
    WaitFlag<EVT>(id);
}

__aicore__ inline uint32_t ScgMin(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline DataCopyExtParams ScgFloatCopyParams(uint32_t elementCount)
{
    return DataCopyExtParams(static_cast<uint16_t>(1), static_cast<uint32_t>(elementCount * sizeof(float)),
                             static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0));
}

__aicore__ inline void ScgLoad16Rows(LocalTensor<float> destination, const GlobalTensor<float>& source,
                                     uint64_t sourceRowStride, uint32_t column0, uint32_t width,
                                     uint32_t destinationStride, const DataCopyPadExtParams<float>& padding)
{
    for (uint32_t row = 0; row < MACE_SC_D; ++row)
    {
        DataCopyPad(destination[row * destinationStride],
                    source[static_cast<uint64_t>(row) * sourceRowStride + column0], ScgFloatCopyParams(width), padding);
    }
}

}  // namespace mace_sc_sparse_cg

#endif  // MACE_SC_SPARSE_CG_DEVICE_UTILS_H_
