# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME sgemm_fp16_cube_reference
         COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_sgemm_fp16_cube.py -q)
add_executable(test_sgemm_fp16_cube_ut ut/op_kernel/test_sgemm_fp16_cube.cpp)
target_include_directories(test_sgemm_fp16_cube_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_sgemm_fp16_cube_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_sgemm_fp16_cube_ut PRIVATE sgemm_fp16_cube_host ascendcl)
add_test(NAME sgemm_fp16_cube_ut COMMAND test_sgemm_fp16_cube_ut)
