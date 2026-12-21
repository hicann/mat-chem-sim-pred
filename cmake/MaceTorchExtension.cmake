# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

function(mace_query_python OUTPUT_VARIABLE DESCRIPTION)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "${ARGN}"
        RESULT_VARIABLE result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error)
    if(NOT result EQUAL 0 OR output STREQUAL "")
        message(FATAL_ERROR "${DESCRIPTION} query failed for ${Python3_EXECUTABLE}: ${error}")
    endif()
    set(${OUTPUT_VARIABLE} "${output}" PARENT_SCOPE)
endfunction()

function(mace_add_torch_extension TARGET_NAME)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    mace_query_python(TORCH_ROOT "Torch root" "import torch, os; print(os.path.dirname(torch.__file__))")
    mace_query_python(TORCH_CXX11_ABI "Torch C++ ABI" "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
    mace_query_python(TORCH_NPU_PATH "Torch-NPU root" "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))")
    if(NOT TORCH_CXX11_ABI MATCHES "^[01]$")
        message(FATAL_ERROR "Unexpected Torch C++ ABI value: ${TORCH_CXX11_ABI}")
    endif()

    set(TORCH_INCLUDE_DIRS ${TORCH_ROOT}/include ${TORCH_ROOT}/include/torch/csrc/api/include)
    set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include ${TORCH_NPU_PATH}/include/third_party/acl/inc)
    set_source_files_properties(${MACE_ASC_SOURCES} PROPERTIES LANGUAGE ASC)
    add_library(${TARGET_NAME} SHARED ${MACE_ASC_SOURCES} ${MACE_CXX_SOURCES})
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
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
endfunction()
