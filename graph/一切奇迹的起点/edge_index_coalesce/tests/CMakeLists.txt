# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME edge_index_coalesce_reference COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_edge_index_coalesce.py -q)
add_executable(ut_edge_index_coalesce ut/op_kernel/test_edge_index_coalesce.cpp)
target_include_directories(ut_edge_index_coalesce PRIVATE ../op_host)
add_test(NAME edge_index_coalesce_ut COMMAND ut_edge_index_coalesce)
