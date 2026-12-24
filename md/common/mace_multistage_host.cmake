# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# The public API orchestrates private stages. Only the registrations and tiling
# sources can be compiled before the stage API headers have been generated.
npu_op_code_gen(
    SRC ${op_registration_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    JOIN_OP_DEF True
)

get_filename_component(mace_name "${custom_opapi_src}" NAME_WE)
file(GLOB stage_api_src "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
list(FILTER stage_api_src EXCLUDE REGEX "/aclnn_${mace_name}\\.cpp$")
if(NOT stage_api_src OR NOT EXISTS "${ASCEND_AUTOGEN_PATH}/aclnn_${mace_name}.h")
    message(FATAL_ERROR "Missing generated ACLNN public header or stage sources for ${mace_name}")
endif()
set_source_files_properties(${stage_api_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${stage_api_src} ${custom_opapi_src})
target_compile_features(cust_opapi PRIVATE cxx_std_17)

file(GLOB proto_src "${ASCEND_AUTOGEN_PATH}/group_op_proto/*.cc" "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
file(GLOB fallback_src "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
set_source_files_properties(${proto_src} ${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH ${op_registration_srcs} ${proto_src})
npu_op_library(cust_optiling TILING ${op_registration_srcs} ${fallback_src})
foreach(lib cust_op_proto cust_optiling)
    target_compile_options(${lib} PRIVATE -fvisibility=hidden)
endforeach()

npu_op_package_add(${package_name} LIBRARY cust_optiling cust_opapi cust_op_proto)

# ASC links a separate shared library from the ACLNN object target. Keep the
# generated stage entry points local, not part of the installed ABI.
set(mace_api_lib "${package_name}_ascendc_cust_opapi")
target_link_options(${mace_api_lib} PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/op_api_exports.map")
set_property(TARGET ${mace_api_lib} APPEND PROPERTY LINK_LIBRARIES ascendcl nnopbase)
