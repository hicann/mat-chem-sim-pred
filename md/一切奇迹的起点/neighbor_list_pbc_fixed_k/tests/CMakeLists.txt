# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME neighbor_list_pbc_fixed_k_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_neighbor_list_pbc_fixed_k.py -q
)
add_executable(test_neighbor_list_pbc_fixed_k_ut ut/op_kernel/test_neighbor_list_pbc_fixed_k.cpp)
target_include_directories(test_neighbor_list_pbc_fixed_k_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_neighbor_list_pbc_fixed_k_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_neighbor_list_pbc_fixed_k_ut PRIVATE neighbor_list_pbc_fixed_k_host neighbor_list_pbc_fixed_k_op_def ascendcl)
add_test(NAME neighbor_list_pbc_fixed_k_ut COMMAND test_neighbor_list_pbc_fixed_k_ut)
