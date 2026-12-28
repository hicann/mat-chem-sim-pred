# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

ascendc_library(body_slice_extract_kernel_lib SHARED
    op_kernel/body_slice_extract_kernel.cpp)
ascendc_include_directories(body_slice_extract_kernel_lib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(body_slice_extract_host SHARED
    op_host/body_slice_extract_host.cpp)
target_include_directories(body_slice_extract_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(body_slice_extract_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(body_slice_extract_host PRIVATE
    ascendcl
    body_slice_extract_kernel_lib)

add_library(body_slice_extract_op_def SHARED
    op_host/body_slice_extract_def.cpp)
target_include_directories(body_slice_extract_op_def PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

install(TARGETS body_slice_extract_host LIBRARY DESTINATION lib)
install(FILES op_host/body_slice_extract_host.h DESTINATION include)
install(FILES msopgen/body_slice_extract_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    add_executable(test_body_slice_extract_host_ut
        tests/test_body_slice_extract_host_ut.cpp)
    target_include_directories(test_body_slice_extract_host_ut PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    target_link_directories(test_body_slice_extract_host_ut PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64)
    target_link_libraries(test_body_slice_extract_host_ut PRIVATE
        ascendcl
        body_slice_extract_host)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME body_slice_extract_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_body_slice_extract.py")
endif()
