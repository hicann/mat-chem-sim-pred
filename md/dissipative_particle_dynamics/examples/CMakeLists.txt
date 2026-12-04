# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# examples/CMakeLists.txt
# DPD算子示例构建配置

# C++示例
add_executable(dpd_ascendc_demo
    dpd_ascendc_demo.cpp
)

# 显式引入 op_host 头文件目录（include_directories 不跨同级目录生效）
target_include_directories(dpd_ascendc_demo PRIVATE ${CMAKE_SOURCE_DIR}/op_host)

target_link_libraries(dpd_ascendc_demo
    dpd_host
)

# 内核库未启用（顶层跳过 op_kernel）时不链接，启用后自动生效
if(TARGET dpd_kernel)
    target_link_libraries(dpd_ascendc_demo dpd_kernel)
endif()

# 设置可执行文件属性
set_target_properties(dpd_ascendc_demo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 安装示例
install(TARGETS dpd_ascendc_demo
    RUNTIME DESTINATION bin
)

install(FILES
    dpd_complete_demo.py
    DESTINATION examples
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
)

# 创建示例数据目录
install(CODE "
    file(MAKE_DIRECTORY \${CMAKE_INSTALL_PREFIX}/examples/data)
")

# 生成示例配置文件
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/example_config.json.in
    ${CMAKE_BINARY_DIR}/examples/example_config.json
    @ONLY
)

install(FILES
    ${CMAKE_BINARY_DIR}/examples/example_config.json
    DESTINATION examples
)

message(STATUS "示例构建配置完成")
message(STATUS "C++示例: dpd_ascendc_demo")
message(STATUS "Python示例: dpd_complete_demo.py")
