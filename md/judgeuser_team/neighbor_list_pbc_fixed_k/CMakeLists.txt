# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_ASC_ARCHITECTURES "dav-2201" CACHE STRING "Target architecture")
    set(CMAKE_ASC_RUN_MODE "npu" CACHE STRING "Run mode: npu or sim")
    find_package(ASC REQUIRED)
    project(neighbor_list_pbc_fixed_k LANGUAGES ASC CXX)
    option(BUILD_TESTS "Build operator tests" ON)
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR NOT ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH} AND NOT "$ENV{ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
        elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND NOT "$ENV{ASCEND_TOOLKIT_HOME}" STREQUAL "")
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
        elseif(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
        endif()
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set_source_files_properties(op_kernel/neighbor_list_pbc_fixed_k_kernel.cpp PROPERTIES LANGUAGE ASC)
add_library(neighbor_list_pbc_fixed_k_kernel SHARED
    op_kernel/neighbor_list_pbc_fixed_k_kernel.cpp)
target_include_directories(neighbor_list_pbc_fixed_k_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_compile_options(neighbor_list_pbc_fixed_k_kernel PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>)
target_link_libraries(neighbor_list_pbc_fixed_k_kernel PRIVATE
    tiling_api register platform unified_dlog dl m graph_base)

add_library(neighbor_list_pbc_fixed_k_host SHARED
    op_host/neighbor_list_pbc_fixed_k_host.cpp)
target_include_directories(neighbor_list_pbc_fixed_k_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_directories(neighbor_list_pbc_fixed_k_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(neighbor_list_pbc_fixed_k_host PRIVATE
    ascendcl
    neighbor_list_pbc_fixed_k_kernel)

install(FILES msopgen/neighbor_list_pbc_fixed_k_msopgen.json DESTINATION msopgen)

if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
