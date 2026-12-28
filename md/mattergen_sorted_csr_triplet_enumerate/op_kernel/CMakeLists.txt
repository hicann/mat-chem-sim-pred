# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
if("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    add_ops_compile_options(ALL OPTIONS -g -O0)
endif()
if(COMMAND add_kernels_compile)
    add_kernels_compile()
elseif(COMMAND add_kernel_compile)
    add_kernel_compile(MattergenSortedCsrTripletEnumerate ${CMAKE_CURRENT_SOURCE_DIR}/mattergen_sorted_csr_triplet_enumerate.cpp)
    add_kernel_compile(MattergenSortedCsrTripletEnumeratePrep ${CMAKE_CURRENT_SOURCE_DIR}/mattergen_sorted_csr_triplet_enumerate_prep.cpp)
    add_kernel_compile(MattergenSortedCsrTripletEnumerateWrite ${CMAKE_CURRENT_SOURCE_DIR}/mattergen_sorted_csr_triplet_enumerate_write.cpp)
    install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernel/
            DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel)
else()
    message(FATAL_ERROR "No supported Ascend C kernel compile function")
endif()
