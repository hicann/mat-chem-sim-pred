# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
option(MACE_BUILD_TORCH "Build the legacy Torch integration" OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(BUILD_TESTS "Build operator tests" ON)
endif()
if(MACE_BUILD_TORCH)
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ASCEND_HOME_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
    find_package(ASC REQUIRED)
    project(mace_sc_sparse_cg LANGUAGES ASC CXX)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MaceTorchExtension.cmake)
    set(MACE_ASC_SOURCES
        op_extension/mace_sc_gen_a_direct_kernel.cpp
        op_extension/mace_sc_sparse_mm_direct_kernel.cpp
        op_extension/mace_sc_tail2_direct_kernel.cpp)
    set(MACE_CXX_SOURCES op_extension/mace_sc_sparse_cg_torch.cpp op_extension/register.cpp)
    mace_add_torch_extension(mace_sc_sparse_cg_ops)
else()
    project(mace_sc_sparse_cg LANGUAGES CXX)
    set(MACE_OP_PRELUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/op_prelude.cmake")
    set(MACE_OPERATOR_CMAKE "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/operator.cmake")
    if(EXISTS "${MACE_OP_PRELUDE}" AND EXISTS "${MACE_OPERATOR_CMAKE}")
        include("${MACE_OP_PRELUDE}")
        if(MATCHEM_CANN_AVAILABLE)
            include("${MACE_OPERATOR_CMAKE}")
            add_matchem_operator(
                NAME mace_sc_sparse_cg
                HOST
                    op_host/mace_sc_sparse_cg_def.cpp
                    op_host/mace_sc_sparse_cg_tiling_impl.cpp
                    op_host/mace_sc_gen_a_def.cpp
                    op_host/mace_sc_gen_a_host.cpp
                    op_host/mace_sc_sparse_mm_def.cpp
                    op_host/mace_sc_sparse_mm_host.cpp
                    op_host/mace_sc_tail2_def.cpp
                    op_host/mace_sc_tail2_host.cpp
                KERNEL
                    op_kernel/mace_sc_gen_a.cpp
                    op_kernel/mace_sc_sparse_mm.cpp
                    op_kernel/mace_sc_tail2.cpp
                SKIP_TESTS TRUE)
            # The public resource anchor is separate: CANN's generated launch helper
            # has the same name as the internal mace_sc_sparse_cg namespace.
            ascendc_library(mace_sc_sparse_cg_public_kernel_lib SHARED op_kernel/mace_sc_sparse_cg.cpp)
        endif()
    endif()
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
