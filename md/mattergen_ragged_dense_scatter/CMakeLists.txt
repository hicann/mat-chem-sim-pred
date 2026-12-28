# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
option(MATTERGEN_BUILD_TORCH "Build the optional Torch direct-invoke integration" OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(BUILD_TESTS "Build operator tests" ON)
endif()
if(MATTERGEN_BUILD_TORCH)
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ASCEND_HOME_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
    find_package(ASC REQUIRED)
    project(mattergen_ragged_dense_scatter LANGUAGES ASC CXX)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MattergenTorchExtension.cmake)
    set(MATTERGEN_ASC_SOURCES op_extension/mattergen_ragged_dense_scatter_direct_kernels.cpp)
    set(MATTERGEN_CXX_SOURCES op_extension/mattergen_ragged_dense_scatter_torch.cpp op_extension/register.cpp)
    mattergen_add_torch_extension(mattergen_ragged_dense_scatter_ops)
else()
    project(mattergen_ragged_dense_scatter LANGUAGES CXX)
    set(MATTERGEN_OP_PRELUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/op_prelude.cmake")
    set(MATTERGEN_OPERATOR_CMAKE "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/operator.cmake")
    if(EXISTS "${MATTERGEN_OP_PRELUDE}" AND EXISTS "${MATTERGEN_OPERATOR_CMAKE}")
        include("${MATTERGEN_OP_PRELUDE}")
        if(MATCHEM_CANN_AVAILABLE)
            include("${MATTERGEN_OPERATOR_CMAKE}")
            add_matchem_operator(
                NAME mattergen_ragged_dense_scatter
                HOST
                    op_host/mattergen_ragged_dense_scatter_def.cpp
                    op_host/mattergen_ragged_dense_scatter_tiling.cpp
                    op_host/mattergen_ragged_dense_scatter_zero_def.cpp
                    op_host/mattergen_ragged_dense_scatter_zero_host.cpp
                    op_host/mattergen_ragged_dense_scatter_copy_def.cpp
                    op_host/mattergen_ragged_dense_scatter_copy_host.cpp
                KERNEL
                    op_kernel/mattergen_ragged_dense_scatter.cpp
                    op_kernel/mattergen_ragged_dense_scatter_zero.cpp
                    op_kernel/mattergen_ragged_dense_scatter_copy.cpp
                SKIP_TESTS TRUE)
        endif()
    endif()
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
