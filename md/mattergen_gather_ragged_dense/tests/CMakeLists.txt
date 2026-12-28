# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_executable(mattergen_gather_ragged_dense_cpu_reference test_cpu_reference.cpp)
add_test(NAME mattergen_gather_ragged_dense_cpu_reference
         COMMAND mattergen_gather_ragged_dense_cpu_reference)

# The ACLNN example is built with the formal OPP target when available. Running
# it through CTest is opt-in because it requires a device and installed kernels.
if(TARGET cust_opapi)
    add_executable(test_aclnn_mattergen_gather_ragged_dense
                   ../examples/test_aclnn_mattergen_gather_ragged_dense.cpp)
    target_include_directories(test_aclnn_mattergen_gather_ragged_dense PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${ASCEND_AUTOGEN_PATH}
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/aclnn
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include/aclnn)
    target_link_libraries(test_aclnn_mattergen_gather_ragged_dense PRIVATE cust_opapi ascendcl nnopbase)
    option(MATTERGEN_ENABLE_NPU_TESTS "Run ACLNN device smoke through CTest" OFF)
    if(MATTERGEN_ENABLE_NPU_TESTS)
        add_test(NAME mattergen_gather_ragged_dense_aclnn_smoke
                 COMMAND test_aclnn_mattergen_gather_ragged_dense 0)
    endif()
endif()
