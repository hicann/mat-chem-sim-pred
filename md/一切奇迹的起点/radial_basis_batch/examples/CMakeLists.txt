# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
add_executable(test_aclnn_radial_basis_batch test_aclnn_radial_basis_batch.cpp)
target_include_directories(test_aclnn_radial_basis_batch PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_aclnn_radial_basis_batch PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_aclnn_radial_basis_batch PRIVATE radial_basis_batch_host radial_basis_batch_op_def ascendcl)
