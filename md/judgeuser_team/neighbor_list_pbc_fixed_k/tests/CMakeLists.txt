# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME neighbor_list_pbc_fixed_k_reference
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
        "${CMAKE_CURRENT_SOURCE_DIR}/test_neighbor_list_pbc_fixed_k.py")

find_package(GTest QUIET)
if(GTest_FOUND)
    add_executable(test_neighbor_list_pbc_fixed_k_ut
        ut/op_kernel/test_neighbor_list_pbc_fixed_k.cpp)
    target_include_directories(test_neighbor_list_pbc_fixed_k_ut PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../op_host")
    target_link_libraries(test_neighbor_list_pbc_fixed_k_ut PRIVATE GTest::gtest_main)
    add_test(NAME neighbor_list_pbc_fixed_k_ut
        COMMAND test_neighbor_list_pbc_fixed_k_ut)
endif()
