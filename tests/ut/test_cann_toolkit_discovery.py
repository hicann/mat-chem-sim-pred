# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check CANN discovery without a toolkit installation."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

PRELUDE = Path(__file__).resolve().parents[2] / "cmake" / "op_prelude.cmake"


@pytest.mark.parametrize("layout", ["compiler/", "aarch64-linux/", ""])
def test_fallback_toolkit_exports_its_own_installation_root(tmp_path, layout):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("cmake is required to check toolkit discovery")

    toolkit = tmp_path / "toolkit with spaces"
    module = toolkit / f"{layout}tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    module.parent.mkdir(parents=True)
    module.write_text(
        'if(NOT ASCEND_CANN_PACKAGE_PATH STREQUAL "$ENV{ASCEND_TOOLKIT_HOME}")\n'
        '    message(FATAL_ERROR "CANN received the wrong installation root")\n'
        'endif()\n',
        encoding="utf-8",
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(toolkit_test LANGUAGES NONE)\n"
        f'include("{PRELUDE.as_posix()}")\n'
        'if(NOT ASCENDC_CMAKE_LOADED)\n'
        '    message(FATAL_ERROR "CANN toolkit was not loaded")\n'
        'endif()\n',
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        ASCEND_CANN_PACKAGE_PATH=(tmp_path / "missing installation").as_posix(),
        ASCEND_TOOLKIT_HOME=toolkit.as_posix(),
        MATCHEM_REQUIRE_CANN="1",
    )
    result = subprocess.run(
        [cmake, "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cache = (tmp_path / "build" / "CMakeCache.txt").read_text(encoding="utf-8")
    assert f"MATCHEM_CANN_TOOLKIT_ROOT:INTERNAL={toolkit.as_posix()}" in cache
