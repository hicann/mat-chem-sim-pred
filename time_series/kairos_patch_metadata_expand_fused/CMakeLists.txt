# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_matchem_operator(
    NAME kairos_patch_metadata_expand_fused
    SKIP_TESTS ON
    KERNEL ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/kairos_patch_metadata_expand_fused_kernel_entry.cpp
    HOST ${CMAKE_CURRENT_SOURCE_DIR}/op_host/kairos_patch_metadata_expand_fused_def.cpp)

# The direct C ABI must load without the GE registration library.
set_target_properties(kairos_patch_metadata_expand_fused_kernel_lib PROPERTIES
    OUTPUT_NAME kairos_patch_metadata_expand_fused_kernel
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
add_library(kairos_patch_metadata_expand_fused_host SHARED op_host/kairos_patch_metadata_expand_fused_host.cpp)
target_include_directories(kairos_patch_metadata_expand_fused_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(kairos_patch_metadata_expand_fused_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(kairos_patch_metadata_expand_fused_host PRIVATE
    ascendcl kairos_patch_metadata_expand_fused_kernel_lib)
set_target_properties(kairos_patch_metadata_expand_fused_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME kairos_patch_metadata_expand_fused_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kairos_patch_metadata_expand_fused_reference.py")
endif()
