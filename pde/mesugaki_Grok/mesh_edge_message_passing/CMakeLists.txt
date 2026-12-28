# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

ascendc_library(mesh_edge_message_passing_kernel_lib SHARED
    op_kernel/mesh_edge_message_passing_kernel.cpp
    op_kernel/mesh_edge_message_passing_mix_kernel.cpp)
ascendc_include_directories(mesh_edge_message_passing_kernel_lib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_library(mesh_edge_message_passing_host SHARED
    op_host/mesh_edge_message_passing_host.cpp)
target_include_directories(mesh_edge_message_passing_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(mesh_edge_message_passing_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(mesh_edge_message_passing_host PRIVATE
    ascendcl
    mesh_edge_message_passing_kernel_lib)

add_library(mesh_edge_message_passing_op_def SHARED
    op_host/mesh_edge_message_passing_def.cpp)
target_include_directories(mesh_edge_message_passing_op_def PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

install(TARGETS mesh_edge_message_passing_host LIBRARY DESTINATION lib)
install(FILES op_host/mesh_edge_message_passing_host.h DESTINATION include)
install(FILES msopgen/mesh_edge_message_passing_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    add_executable(test_mesh_edge_message_passing_host_ut
        tests/test_mesh_edge_message_passing_host_ut.cpp)
    target_include_directories(test_mesh_edge_message_passing_host_ut PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    target_link_directories(test_mesh_edge_message_passing_host_ut PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64)
    target_link_libraries(test_mesh_edge_message_passing_host_ut PRIVATE
        ascendcl
        mesh_edge_message_passing_host)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME mesh_edge_message_passing_reference
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mesh_edge_message_passing.py")
endif()
