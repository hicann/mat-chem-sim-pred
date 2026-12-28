# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME radial_basis_batch_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_radial_basis_batch.py -q
)
add_executable(test_radial_basis_batch_ut ut/op_kernel/test_radial_basis_batch.cpp)
target_include_directories(test_radial_basis_batch_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_radial_basis_batch_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_radial_basis_batch_ut PRIVATE radial_basis_batch_host radial_basis_batch_op_def ascendcl)
add_test(NAME radial_basis_batch_ut COMMAND test_radial_basis_batch_ut)
