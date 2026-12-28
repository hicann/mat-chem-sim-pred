# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
ascendc_library(fft3d_batch_complex_kernel SHARED
    op_kernel/fft3d_batch_complex_kernel.cpp)
ascendc_include_directories(fft3d_batch_complex_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(fft3d_batch_complex_host SHARED
    op_host/fft3d_batch_complex_host.cpp)
target_include_directories(fft3d_batch_complex_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(fft3d_batch_complex_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(fft3d_batch_complex_host
    ascendcl
    fft3d_batch_complex_kernel)

install(FILES msopgen/fft3d_batch_complex_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME fft3d_batch_complex_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fft3d_batch_complex.py")
    find_package(GTest QUIET)
    if(GTest_FOUND)
        add_executable(test_fft3d_batch_complex_ut
            tests/ut/op_kernel/test_fft3d_batch_complex.cpp)
        target_include_directories(test_fft3d_batch_complex_ut PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${ASCEND_CANN_PACKAGE_PATH}/include)
        target_link_libraries(test_fft3d_batch_complex_ut PRIVATE
            fft3d_batch_complex_host
            GTest::gtest_main)
        add_test(NAME fft3d_batch_complex_ut
            COMMAND test_fft3d_batch_complex_ut)
    endif()
endif()
