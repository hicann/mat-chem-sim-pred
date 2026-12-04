/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <cstdint>

extern "C" uint64_t aclnnDimeNetTripletEnumerateFusedGetWorkspaceSize(int64_t nodes, int64_t edges, int64_t capacity);
extern "C" int32_t aclnnDimeNetTripletEnumerateFused(void* row_ptr, void* source_index, void* idx_i, void* idx_j,
                                                     void* idx_k, void* idx_kj, void* idx_ji, void* counts,
                                                     int64_t nodes, int64_t edges, int64_t capacity, void* workspace,
                                                     uint64_t workspace_size, void* stream);
