# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME cg_tensor_product_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_cg_tensor_product.py -q
)
add_executable(test_cg_tensor_product_ut ut/op_kernel/test_cg_tensor_product.cpp)
target_include_directories(test_cg_tensor_product_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_cg_tensor_product_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_cg_tensor_product_ut PRIVATE cg_tensor_product_host ascendcl)
add_test(NAME cg_tensor_product_ut COMMAND test_cg_tensor_product_ut)
