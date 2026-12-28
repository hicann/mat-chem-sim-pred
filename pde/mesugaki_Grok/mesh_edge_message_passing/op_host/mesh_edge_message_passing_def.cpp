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

namespace matchem_pde {

struct MeshEdgeMessagePassingMetadata {
    static constexpr const char* kOpName = "MeshEdgeMessagePassing";
    static constexpr int64_t kMaxNodes = 1048576;
    static constexpr int64_t kMaxEdges = 4194304;
    static constexpr int64_t kMaxFeatureDim = 256;
};

}  // namespace matchem_pde
