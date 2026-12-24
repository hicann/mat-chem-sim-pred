# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_matchem_operator(
    NAME quantile_huber_monotonic_rearrange_grad_fused
    SKIP_TESTS ON
    KERNEL ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/quantile_huber_monotonic_rearrange_grad_kernel_entry.cpp
    HOST ${CMAKE_CURRENT_SOURCE_DIR}/op_host/quantile_huber_monotonic_rearrange_grad_fused_def.cpp)

# Direct launch must not load the graph registration library.
set_target_properties(quantile_huber_monotonic_rearrange_grad_fused_kernel_lib PROPERTIES
    OUTPUT_NAME quantile_huber_monotonic_rearrange_grad_kernel
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
add_library(quantile_huber_monotonic_rearrange_grad_host SHARED
    op_host/quantile_huber_monotonic_rearrange_grad_host.cpp)
target_include_directories(quantile_huber_monotonic_rearrange_grad_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(quantile_huber_monotonic_rearrange_grad_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(quantile_huber_monotonic_rearrange_grad_host PRIVATE
    quantile_huber_monotonic_rearrange_grad_fused_kernel_lib ascendcl)
set_target_properties(quantile_huber_monotonic_rearrange_grad_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    BUILD_RPATH "$ORIGIN")

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME quantile_huber_monotonic_rearrange_grad_fused_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quantile_huber_monotonic_rearrange_grad_reference.py")
endif()
