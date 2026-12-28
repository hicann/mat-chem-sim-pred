# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME bucket_pack_mask_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_bucket_pack_mask.py -q
)
add_executable(test_bucket_pack_mask_ut ut/op_kernel/test_bucket_pack_mask.cpp)
target_include_directories(test_bucket_pack_mask_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_bucket_pack_mask_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_bucket_pack_mask_ut PRIVATE bucket_pack_mask_host ascendcl)
add_test(NAME bucket_pack_mask_ut COMMAND test_bucket_pack_mask_ut)
