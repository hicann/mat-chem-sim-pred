# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_subdirectory(ut)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -I -c "import pytest, torch"
        RESULT_VARIABLE MATTERGEN_RDS_PYTEST_AVAILABLE
        OUTPUT_QUIET
        ERROR_QUIET)
    if(MATTERGEN_RDS_PYTEST_AVAILABLE EQUAL 0)
        add_test(NAME mattergen_ragged_dense_scatter_golden_pytest
                 COMMAND ${Python3_EXECUTABLE} -m pytest -q test_mattergen_ragged_dense_scatter.py
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(mattergen_ragged_dense_scatter_golden_pytest
                             PROPERTIES ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    endif()
endif()
