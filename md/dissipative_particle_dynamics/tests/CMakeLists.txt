# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# tests/CMakeLists.txt
# DPD算子测试构建配置

# BUILD_TESTS 由顶层 CMakeLists.txt 声明（默认 OFF，UT 需显式开启）
# 设置测试选项
option(BUILD_PYTHON_TESTS "构建Python测试" ON)

if(BUILD_TESTS)
    # 查找Google Test
    find_package(GTest REQUIRED)

    # 单元测试配置
    add_subdirectory(ut)

    # 安装测试数据
    install(DIRECTORY test_dpd_op.py
        DESTINATION tests
    )

    # 安装测试数据文件
    install(DIRECTORY ut/op_kernel/dpd_test_data/
        DESTINATION tests/data
    )
endif()

if(BUILD_PYTHON_TESTS AND Python3_FOUND)
    # 安装Python测试脚本
    install(FILES test_dpd_op.py
        DESTINATION tests
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                    GROUP_READ GROUP_EXECUTE
                    WORLD_READ WORLD_EXECUTE
    )

    # 创建测试数据目录
    install(CODE "
        file(MAKE_DIRECTORY \${CMAKE_INSTALL_PREFIX}/tests/data)
    ")
endif()

message(STATUS "测试构建配置完成")
message(STATUS "单元测试: ${BUILD_TESTS}")
message(STATUS "Python测试: ${BUILD_PYTHON_TESTS}")
