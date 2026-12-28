# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
ascendc_library(neighbor_list_pbc_fixed_k_kernel SHARED
    op_kernel/neighbor_list_pbc_fixed_k_kernel.cpp)
ascendc_include_directories(neighbor_list_pbc_fixed_k_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(neighbor_list_pbc_fixed_k_host SHARED
    op_host/neighbor_list_pbc_fixed_k_host.cpp)
target_include_directories(neighbor_list_pbc_fixed_k_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(neighbor_list_pbc_fixed_k_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(neighbor_list_pbc_fixed_k_host
    ascendcl
    neighbor_list_pbc_fixed_k_kernel)

install(FILES msopgen/neighbor_list_pbc_fixed_k_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME neighbor_list_pbc_fixed_k_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_neighbor_list_pbc_fixed_k.py")
    find_package(GTest QUIET)
    if(GTest_FOUND)
        add_executable(test_neighbor_list_pbc_fixed_k_ut
            tests/ut/op_kernel/test_neighbor_list_pbc_fixed_k.cpp)
        target_include_directories(test_neighbor_list_pbc_fixed_k_ut PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${ASCEND_CANN_PACKAGE_PATH}/include)
        target_link_libraries(test_neighbor_list_pbc_fixed_k_ut PRIVATE
            neighbor_list_pbc_fixed_k_host
            GTest::gtest_main)
        add_test(NAME neighbor_list_pbc_fixed_k_ut
            COMMAND test_neighbor_list_pbc_fixed_k_ut)
    endif()
endif()
