# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

function(mattergen_add_torch_extension TARGET_NAME)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch, os; print(os.path.dirname(torch.__file__))"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE TORCH_ROOT
        RESULT_VARIABLE TORCH_ROOT_RESULT
        ERROR_VARIABLE TORCH_ROOT_ERROR)
    if(NOT TORCH_ROOT_RESULT STREQUAL "0" OR TORCH_ROOT STREQUAL "" OR NOT IS_DIRECTORY "${TORCH_ROOT}")
        message(FATAL_ERROR
            "Failed to locate a usable PyTorch installation: result=${TORCH_ROOT_RESULT}, "
            "path=${TORCH_ROOT}, error=${TORCH_ROOT_ERROR}")
    endif()
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE TORCH_CXX11_ABI
        RESULT_VARIABLE TORCH_CXX11_ABI_RESULT
        ERROR_VARIABLE TORCH_CXX11_ABI_ERROR)
    if(NOT TORCH_CXX11_ABI_RESULT STREQUAL "0" OR NOT TORCH_CXX11_ABI MATCHES "^[01]$")
        message(FATAL_ERROR
            "Failed to determine the PyTorch C++11 ABI: result=${TORCH_CXX11_ABI_RESULT}, "
            "value=${TORCH_CXX11_ABI}, error=${TORCH_CXX11_ABI_ERROR}")
    endif()
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE TORCH_NPU_PATH
        RESULT_VARIABLE TORCH_NPU_RESULT
        ERROR_VARIABLE TORCH_NPU_ERROR)
    if(NOT TORCH_NPU_RESULT STREQUAL "0" OR TORCH_NPU_PATH STREQUAL "" OR NOT IS_DIRECTORY "${TORCH_NPU_PATH}")
        message(FATAL_ERROR
            "Failed to locate a usable torch-npu installation: result=${TORCH_NPU_RESULT}, "
            "path=${TORCH_NPU_PATH}, error=${TORCH_NPU_ERROR}")
    endif()

    set(MATTERGEN_NPU_ARCH "dav-2201" CACHE STRING "Architecture passed to the Ascend C compiler")
    if(NOT MATTERGEN_NPU_ARCH MATCHES "^[A-Za-z0-9_.+-]+$")
        message(FATAL_ERROR "Invalid MATTERGEN_NPU_ARCH=${MATTERGEN_NPU_ARCH}")
    endif()

    set(TORCH_INCLUDE_DIRS ${TORCH_ROOT}/include ${TORCH_ROOT}/include/torch/csrc/api/include)
    set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include ${TORCH_NPU_PATH}/include/third_party/acl/inc)
    set_source_files_properties(${MATTERGEN_ASC_SOURCES} PROPERTIES LANGUAGE ASC)
    add_library(${TARGET_NAME} SHARED ${MATTERGEN_ASC_SOURCES} ${MATTERGEN_CXX_SOURCES})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        ${CMAKE_CURRENT_SOURCE_DIR}/op_extension
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${TORCH_INCLUDE_DIRS}
        ${TORCH_NPU_INCLUDE_DIRS}
        ${Python3_INCLUDE_DIRS}
        "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
    target_link_directories(${TARGET_NAME} PRIVATE
        "$ENV{ASCEND_HOME_PATH}/lib64"
        "$ENV{ASCEND_HOME_PATH}/aarch64-linux/lib64"
        ${TORCH_ROOT}/lib
        ${TORCH_NPU_PATH}/lib)
    target_link_libraries(${TARGET_NAME} PRIVATE
        torch_npu torch torch_cpu c10 torch_python
        tiling_api register platform unified_dlog dl m graph_base ascendcl ascendc_runtime)
    target_compile_definitions(${TARGET_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}>)
    target_compile_options(${TARGET_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${MATTERGEN_NPU_ARCH}>)
endfunction()
