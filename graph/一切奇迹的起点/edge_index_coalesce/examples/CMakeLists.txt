# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
add_executable(test_aclnn_edge_index_coalesce test_aclnn_edge_index_coalesce.cpp)
target_include_directories(test_aclnn_edge_index_coalesce PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_aclnn_edge_index_coalesce PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_aclnn_edge_index_coalesce PRIVATE edge_index_coalesce_host ascendcl)
