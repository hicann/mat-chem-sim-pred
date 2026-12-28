# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
add_executable(test_aclnn_spherical_harmonics_ylm test_aclnn_spherical_harmonics_ylm.cpp)
target_include_directories(test_aclnn_spherical_harmonics_ylm PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_aclnn_spherical_harmonics_ylm PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_aclnn_spherical_harmonics_ylm PRIVATE spherical_harmonics_ylm_host spherical_harmonics_ylm_op_def ascendcl)
