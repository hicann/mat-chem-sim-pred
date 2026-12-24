# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

ascendc_library(toto2_quantile_sort9_kernel SHARED
    op_kernel/toto2_quantile_sort9_kernel.cpp)
ascendc_include_directories(toto2_quantile_sort9_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(toto2_quantile_sort9_host SHARED
    op_host/toto2_quantile_sort9_host.cpp)
target_include_directories(toto2_quantile_sort9_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(toto2_quantile_sort9_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(toto2_quantile_sort9_host
    ascendcl
    toto2_quantile_sort9_kernel)

install(FILES msopgen/toto2_quantile_sort9_fused_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME toto2_quantile_sort9_fused_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_toto_sort9_reference.py")
endif()
