# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
add_executable(test_aclnn_quant_scale_calib test_aclnn_quant_scale_calib.cpp)
target_include_directories(test_aclnn_quant_scale_calib PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_aclnn_quant_scale_calib PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_aclnn_quant_scale_calib PRIVATE quant_scale_calib_host ascendcl)
