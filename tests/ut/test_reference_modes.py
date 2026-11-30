# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise reference policy with real pytest runs, without installing NPU dependencies."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def run_reference(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt" and (git := shutil.which("git")):
        git_bash = Path(git).resolve().parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            bash = str(git_bash)
    if not bash:
        pytest.skip("bash is required for build-script tests")
    op = tmp_path / "example_op"
    (op / "tests").mkdir(parents=True)
    # Dependency installation is outside this test; delegate actual pytest execution.
    launcher = tmp_path / "test-python"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi\n'
        'if [ "$1" = "-" ]; then cat >/dev/null; exit 0; fi\n'
        'exec "$TEST_PYTHON" "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)

    def run(test_code, mode=None, reference=False, golden=False, files=None):
        (op / "tests" / "test_values.py").write_text(test_code, encoding="utf-8")
        if reference:
            (op / "reference").mkdir()
            (op / "reference" / "reference.py").write_text(
                "EXPECTED = 3\n", encoding="utf-8"
            )
        if golden:
            assets = op / "tests" / "assets"
            assets.mkdir()
            (assets / "golden.py").write_text("EXPECTED = 3\n", encoding="utf-8")
        for relative, content in (files or {}).items():
            path = op / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        script = """
set -e
source "$CHECK_REPO/scripts/lib/common.sh"
source "$CHECK_REPO/scripts/lib/ops.sh"
source "$CHECK_REPO/scripts/build_options.sh"
source "$CHECK_REPO/scripts/build_reference.sh"
ALL_OPERATORS=(example_op)
[ -z "$TEST_MODE" ] || REFERENCE_MODE="$TEST_MODE"
run_reference_tests "" "" ""
"""
        env = dict(os.environ)
        env.update(
            CHECK_REPO=ROOT.as_posix(),
            PYTHON_BIN=launcher.as_posix(),
            TEST_PYTHON=Path(sys.executable).as_posix(),
            TEST_MODE=mode or "",
            PYTHONUTF8="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        return subprocess.run(
            [bash, "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )

    return run


@pytest.mark.parametrize("mode", [None, "auto", "off"])
def test_inline_expected_results_run_without_reference_directory(run_reference, mode):
    result = run_reference("def test_value():\n    assert 1 + 2 == 3\n", mode)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_default_accepts_golden_under_test_assets(run_reference):
    result = run_reference(
        "import runpy\nfrom pathlib import Path\n"
        "def test_value():\n"
        "    golden = runpy.run_path(str(Path(__file__).parent / 'assets' / 'golden.py'))\n"
        "    assert 1 + 2 == golden['EXPECTED']\n",
        golden=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


@pytest.mark.parametrize("mode", [None, "auto", "off"])
def test_actual_test_failures_are_not_waived(run_reference, mode):
    result = run_reference("def test_value():\n    assert 1 + 2 == 4\n", mode)
    assert result.returncode != 0
    assert "1 failed" in result.stdout


def test_required_keeps_legacy_directory_contract(run_reference):
    result = run_reference("def test_value():\n    assert 1 + 2 == 3\n", "required")
    assert result.returncode != 0
    assert "REF-MISSING" in result.stdout


@pytest.mark.parametrize("mode", [None, "required"])
def test_existing_reference_layout_still_runs(run_reference, mode):
    result = run_reference(
        "from reference.reference import EXPECTED\n"
        "def test_value():\n    assert 1 + 2 == EXPECTED\n",
        mode,
        reference=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_auto_rejects_missing_imported_reference(run_reference):
    result = run_reference(
        "from reference.reference import EXPECTED\n"
        "def test_value():\n    assert 1 + 2 == EXPECTED\n",
        "auto",
    )
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stdout


@pytest.mark.parametrize(
    ("test_code", "files"),
    [
        (
            (
                "from shared import reference\n"
                "def test_value():\n    assert 1 + 2 == reference\n"
            ),
            {"shared.py": "reference = 3\n"},
        ),
        (
            (
                "def test_value():\n"
                "    expected = {'reference': 3}\n"
                "    assert 1 + 2 == expected['reference']\n"
            ),
            {},
        ),
        (
            (
                "from reference.helper import EXPECTED\n"
                "def test_value():\n    assert 1 + 2 == EXPECTED\n"
            ),
            {"reference/helper.py": "EXPECTED = 3\n"},
        ),
    ],
)
def test_auto_leaves_reference_names_and_modules_to_pytest(
    run_reference, test_code, files
):
    result = run_reference(test_code, files=files)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
