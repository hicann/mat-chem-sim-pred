# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME sliding_window_gather_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_sliding_window_gather.py -q
)
add_executable(test_sliding_window_gather_ut ut/op_kernel/test_sliding_window_gather.cpp)
target_include_directories(test_sliding_window_gather_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_sliding_window_gather_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_sliding_window_gather_ut PRIVATE sliding_window_gather_host ascendcl)
add_test(NAME sliding_window_gather_ut COMMAND test_sliding_window_gather_ut)
