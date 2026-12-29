# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(neighbor_list_pbc_fixed_k LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ASCENDC_CMAKE_LOADED)
    if(NOT ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
        elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
        else()
            set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
        endif()
    endif()
    set(SOC_VERSION "Ascend910B1" CACHE STRING "SOC version")
    if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tikcpp/ascendc_kernel_cmake")
        set(ASCENDC_CMAKE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tikcpp/ascendc_kernel_cmake")
    elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
        set(ASCENDC_CMAKE_PATH "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
    elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake")
        set(ASCENDC_CMAKE_PATH "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake")
    else()
        message(FATAL_ERROR "Cannot find ascendc_kernel_cmake")
    endif()
    include(${ASCENDC_CMAKE_PATH}/ascendc.cmake)
endif()

ascendc_library(neighbor_list_pbc_fixed_k_kernel_lib SHARED op_kernel/neighbor_list_pbc_fixed_k_kernel.cpp)

add_library(neighbor_list_pbc_fixed_k_host SHARED op_host/neighbor_list_pbc_fixed_k_host.cpp)
target_include_directories(neighbor_list_pbc_fixed_k_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include op_host)
target_link_directories(neighbor_list_pbc_fixed_k_host PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(neighbor_list_pbc_fixed_k_host PRIVATE ascendcl neighbor_list_pbc_fixed_k_kernel_lib)
set_target_properties(neighbor_list_pbc_fixed_k_host PROPERTIES INSTALL_RPATH "$ORIGIN")

add_library(neighbor_list_pbc_fixed_k_op_def SHARED op_host/neighbor_list_pbc_fixed_k_def.cpp)
target_include_directories(neighbor_list_pbc_fixed_k_op_def PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)

enable_testing()
add_subdirectory(examples)
add_subdirectory(tests)

install(TARGETS neighbor_list_pbc_fixed_k_host neighbor_list_pbc_fixed_k_kernel_lib neighbor_list_pbc_fixed_k_op_def LIBRARY DESTINATION lib)
install(FILES op_host/neighbor_list_pbc_fixed_k_host.h DESTINATION include)
