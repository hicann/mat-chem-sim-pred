# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME revin_norm_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_revin_norm.py -q
)
add_executable(test_revin_norm_ut ut/op_kernel/test_revin_norm.cpp)
target_include_directories(test_revin_norm_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_revin_norm_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_revin_norm_ut PRIVATE revin_norm_host ascendcl)
add_test(NAME revin_norm_ut COMMAND test_revin_norm_ut)
