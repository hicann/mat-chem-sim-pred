# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep style diagnostics separate from correctness and security gates."""

import importlib.util
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STYLE_HOOKS = {"clang-format", "ruff-format", "codespell"}


def test_only_style_hooks_are_advisory():
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    manual = {name for name, hook in hooks.items() if hook.get("stages") == ["manual"]}
    assert manual == STYLE_HOOKS
    for name, hook in hooks.items():
        if name not in STYLE_HOOKS:
            # Remote hook manifests can declare manual too, overriding default_stages.
            assert hook.get("stages") == ["pre-commit"], name
    assert "--fix" not in hooks["ruff-check"].get("args", [])
    assert "E9,F" in hooks["ruff-check"]["args"]
    assert "--dry-run" in hooks["clang-format"]["args"]
    assert "-i" not in hooks["clang-format"]["args"]
    assert hooks["clang-format"].get("entry") == "clang-format"
    assert "--check" in hooks["ruff-format"]["args"]
    for name in STYLE_HOOKS:
        # pre-commit normalizes away ./; tools must not treat filenames as flags.
        assert hooks[name]["args"][-1] == "--", name


@pytest.fixture
def workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(
        (ROOT / ".gitcode/workflows/mat-chem-sim-pred_actions.yml").read_text(
            encoding="utf-8"
        )
    )


def test_style_job_is_advisory(workflow):
    jobs = workflow["stages"]["stage2"]["jobs"]
    assert "continue-on-error" not in jobs["JOB_style"]
    assert jobs["JOB_style"]["permissions"] == {
        "repository": "read",
        "id-token": "write",
    }
    style_steps = jobs["JOB_style"]["steps"]
    assert (
        next(step for step in style_steps if step.get("uses") == "checkout")["with"][
            "fetch-depth"
        ]
        >= 2
    )
    assert any(
        step.get("uses") == "obs-download"
        and "run_style_advisory.sh" in step.get("with", {}).get("key", "")
        for step in style_steps
    )
    assert any(
        "run_style_advisory.sh" in step.get("run", "")
        and ".gitcode/scripts/" not in step.get("run", "")
        for step in style_steps
    )
    style_script = (ROOT / ".gitcode/scripts/run_style_advisory.sh").read_text(
        encoding="utf-8"
    )
    assert "--advisory" in style_script
    assert "exit 0" in style_script


def test_codecheck_and_prediction_reference_are_blocking(workflow):
    jobs = workflow["stages"]["stage2"]["jobs"]
    assert not jobs["JOB_codecheck"].get("continue-on-error", False)
    reference = workflow["stages"]["stage_reference"]["jobs"][
        "JOB_prediction_reference"
    ]
    assert not reference.get("continue-on-error", False)
    assert any(
        step.get("uses") == "obs-download"
        and "test_reference_policy.sh" in step.get("with", {}).get("key", "")
        for step in reference["steps"]
    )
    assert any(
        "test_reference_policy.sh" in step.get("run", "")
        and ".gitcode/scripts/" not in step.get("run", "")
        for step in reference["steps"]
    )
    policy_script = (ROOT / ".gitcode/scripts/test_reference_policy.sh").read_text(
        encoding="utf-8"
    )
    assert "test_reference_modes.py" in policy_script
    assert "test_style_policy.py" in policy_script
    assert "PIP_INDEX_URL" in policy_script


@pytest.fixture
def style_runner():
    path = ROOT / "scripts/check_style.py"
    assert path.is_file(), "advisory style runner is missing"
    spec = importlib.util.spec_from_file_location("style_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_filelist_preserves_spaces_filters_deleted_and_reports_failure(
    style_runner, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "with space.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "plain.cpp").write_text("int value;\n", encoding="utf-8")
    filelist = tmp_path / "files.txt"
    filelist.write_text(
        "with space.py\nplain.cpp\ndeleted.py\nplain.cpp\n", encoding="utf-8"
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs.get("check") is False
        assert not kwargs.get("shell", False)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(style_runner.subprocess, "run", run)
    assert style_runner.main(["--filelist", str(filelist)]) == 1
    assert commands == [
        [
            sys.executable,
            "-m",
            "pre_commit",
            "run",
            "--hook-stage",
            "manual",
            "--show-diff-on-failure",
            "--files",
            "./with space.py",
            "./plain.cpp",
        ]
    ]


def test_empty_filelist_does_not_scan_whole_repository(
    style_runner, tmp_path, monkeypatch
):
    filelist = tmp_path / "empty.txt"
    filelist.write_text("", encoding="utf-8")

    def unexpected_run(*args, **kwargs):
        pytest.fail("empty change list must not invoke all-file style checks")

    monkeypatch.setattr(style_runner.subprocess, "run", unexpected_run)
    assert style_runner.main(["--filelist", str(filelist)]) == 0


def test_all_files_requires_explicit_option(style_runner, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(style_runner.subprocess, "run", run)
    assert style_runner.main(["--all-files"]) == 0
    assert commands[0][-1] == "--all-files"


@pytest.mark.parametrize("nul", [False, True])
def test_real_git_filelist_preserves_spaces_apostrophes_and_unicode(
    style_runner, tmp_path, monkeypatch, nul
):
    monkeypatch.chdir(tmp_path)
    names = ["with space.py", "author's.py", "caf\u00e9.py"]
    for name in names:
        (tmp_path / name).write_text("value = 1\n", encoding="utf-8")
    git_bin = shutil.which("git")
    assert git_bin is not None
    subprocess.run([git_bin, "init", "-q"], check=True, capture_output=True)
    subprocess.run([git_bin, "add", "--", *names], check=True, capture_output=True)
    command = [
        git_bin,
        "-c",
        "core.quotePath=false",
        "diff",
        "--cached",
        "--name-only",
        "--diff-filter=AM",
    ]
    if nul:
        command.append("-z")
    filelist = tmp_path / "files.txt"
    filelist.write_bytes(subprocess.check_output(command))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(style_runner.subprocess, "run", run)
    assert style_runner.main(["--filelist", str(filelist)]) == 0
    files_start = commands[0].index("--files") + 1
    assert set(commands[0][files_start:]) == {"./" + name for name in names}


def test_git_c_quoted_names_are_decoded(style_runner, tmp_path):
    filelist = tmp_path / "files.txt"
    filelist.write_bytes(b'"tab\\tname.py"\n"caf\\303\\251.py"\n')
    assert style_runner.read_filelist(filelist) == ["tab\tname.py", "caf\u00e9.py"]


def test_advisory_mode_exits_zero_on_style_failure(
    style_runner, tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plain.cpp").write_text("int value;\n", encoding="utf-8")
    filelist = tmp_path / "files.txt"
    filelist.write_text("plain.cpp\n", encoding="utf-8")

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(style_runner.subprocess, "run", run)
    with caplog.at_level(logging.INFO):
        assert style_runner.main(["--filelist", str(filelist), "--advisory"]) == 0
    assert "advisory mode exits 0" in caplog.text
