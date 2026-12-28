# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME body_slice_extract_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_body_slice_extract.py -q
)
find_package(GTest QUIET)
if(GTest_FOUND)
    add_executable(test_body_slice_extract_ut ut/op_kernel/test_body_slice_extract.cpp)
    target_include_directories(
        test_body_slice_extract_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include
    )
    target_link_directories(test_body_slice_extract_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
    target_link_libraries(
        test_body_slice_extract_ut PRIVATE body_slice_extract_host ascendcl GTest::gtest GTest::gtest_main
    )
    add_test(NAME body_slice_extract_ut COMMAND test_body_slice_extract_ut)
endif()
