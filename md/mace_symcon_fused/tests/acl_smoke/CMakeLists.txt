# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

add_executable(test_mace_symcon_fused
    test_mace_symcon_fused.cpp)
target_include_directories(test_mace_symcon_fused PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include ../../op_host)
target_link_directories(test_mace_symcon_fused PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(test_mace_symcon_fused PRIVATE
    mace_symcon_fused_host ascendcl)
set_target_properties(test_mace_symcon_fused PROPERTIES
    BUILD_RPATH
        "${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib;${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_options(test_mace_symcon_fused PRIVATE
    "-Wl,-rpath,$ORIGIN/../.." "-Wl,-rpath,$ORIGIN/../../lib")
add_test(NAME mace_symcon_fused_smoke
    COMMAND test_mace_symcon_fused 0)
set(smoke_library_path
    "$<TARGET_FILE_DIR:mace_symcon_fused_host>:${CMAKE_BINARY_DIR}/lib:${ASCEND_CANN_PACKAGE_PATH}/lib64:$ENV{LD_LIBRARY_PATH}")
set_tests_properties(mace_symcon_fused_smoke PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${smoke_library_path}")
