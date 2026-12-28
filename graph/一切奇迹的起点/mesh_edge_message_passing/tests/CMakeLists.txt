# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME mesh_edge_message_passing_reference COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_mesh_edge_message_passing.py -q)
add_executable(ut_mesh_edge_message_passing ut/op_kernel/test_mesh_edge_message_passing.cpp)
target_include_directories(ut_mesh_edge_message_passing PRIVATE ../op_host)
add_test(NAME mesh_edge_message_passing_ut COMMAND ut_mesh_edge_message_passing)
