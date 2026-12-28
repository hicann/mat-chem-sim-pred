# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME spherical_harmonics_ylm_reference
    COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_spherical_harmonics_ylm.py -q
)
add_executable(test_spherical_harmonics_ylm_ut ut/op_kernel/test_spherical_harmonics_ylm.cpp)
target_include_directories(test_spherical_harmonics_ylm_ut PRIVATE ../op_host ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(test_spherical_harmonics_ylm_ut PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_spherical_harmonics_ylm_ut PRIVATE spherical_harmonics_ylm_host spherical_harmonics_ylm_op_def ascendcl)
add_test(NAME spherical_harmonics_ylm_ut COMMAND test_spherical_harmonics_ylm_ut)
