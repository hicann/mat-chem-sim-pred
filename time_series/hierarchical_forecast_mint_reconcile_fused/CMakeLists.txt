# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_matchem_operator(
    NAME hierarchical_forecast_mint_reconcile_fused
    SKIP_TESTS ON
    KERNEL ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/hierarchical_forecast_mint_reconcile_kernel.cpp
    HOST
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/hierarchical_forecast_mint_reconcile_fused_def.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/hierarchical_forecast_mint_reconcile_host.cpp)
