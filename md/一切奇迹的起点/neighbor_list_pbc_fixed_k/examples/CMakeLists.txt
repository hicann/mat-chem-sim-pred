# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
add_executable(test_aclnn_neighbor_list_pbc_fixed_k test_aclnn_neighbor_list_pbc_fixed_k.cpp)
target_include_directories(test_aclnn_neighbor_list_pbc_fixed_k PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_aclnn_neighbor_list_pbc_fixed_k PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_aclnn_neighbor_list_pbc_fixed_k PRIVATE neighbor_list_pbc_fixed_k_host neighbor_list_pbc_fixed_k_op_def ascendcl)
