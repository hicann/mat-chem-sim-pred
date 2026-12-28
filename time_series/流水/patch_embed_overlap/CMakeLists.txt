# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
ascendc_library(patch_embed_overlap_kernel SHARED
    op_kernel/patch_embed_overlap_kernel.cpp)
ascendc_include_directories(patch_embed_overlap_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(patch_embed_overlap_host SHARED
    op_host/patch_embed_overlap_host.cpp)
target_include_directories(patch_embed_overlap_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(patch_embed_overlap_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(patch_embed_overlap_host
    ascendcl
    patch_embed_overlap_kernel)

install(FILES msopgen/patch_embed_overlap_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME patch_embed_overlap_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_patch_embed_overlap.py")
    find_package(GTest QUIET)
    if(GTest_FOUND)
        add_executable(test_patch_embed_overlap_ut
            tests/ut/op_kernel/test_patch_embed_overlap.cpp)
        target_include_directories(test_patch_embed_overlap_ut PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${ASCEND_CANN_PACKAGE_PATH}/include)
        target_link_libraries(test_patch_embed_overlap_ut PRIVATE
            patch_embed_overlap_host
            GTest::gtest_main)
        add_test(NAME patch_embed_overlap_ut
            COMMAND test_patch_embed_overlap_ut)
    endif()
endif()
