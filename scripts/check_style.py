# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run read-only style diagnostics; CI marks this separate job as advisory."""

import argparse
import ast
import logging
import subprocess
import sys
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def read_filelist(path):
    data = path.read_bytes()
    if b"\0" in data:
        return [
            name.decode("utf-8", errors="surrogateescape")
            for name in data.split(b"\0")
            if name
        ]
    names = []
    for line in data.decode("utf-8").splitlines():
        if not line:
            continue
        # Git leaves spaces/apostrophes plain, but C-quotes tabs and other special names.
        if line.startswith('"') and line.endswith('"'):
            literal = "b" + line.encode("utf-8").decode(
                "ascii", errors="backslashreplace"
            )
            line = ast.literal_eval(literal).decode("utf-8", errors="surrogateescape")
        names.append(line)
    return names


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--filelist", type=Path, help="CI pre-commit file list")
    selection.add_argument(
        "--all-files", action="store_true", help="explicitly scan all tracked files"
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="report style issues without returning a non-zero exit code",
    )
    args = parser.parse_args(argv)
    command = [
        sys.executable,
        "-m",
        "pre_commit",
        "run",
        "--hook-stage",
        "manual",
        "--show-diff-on-failure",
    ]
    if args.all_files:
        command.append("--all-files")
    else:
        names = read_filelist(args.filelist)
        files = list(
            dict.fromkeys("./" + name for name in names if Path(name).is_file())
        )
        if not files:
            LOGGER.info("[style] No existing changed files; nothing to check.")
            return 0
        command.extend(["--files", *files])
    LOGGER.info("[style] Diagnostics only; this CI job does not block the PR.")
    returncode = subprocess.run(command, check=False).returncode
    if returncode != 0 and args.advisory:
        LOGGER.warning(
            "[style] Style issues reported above (exit %s); "
            "advisory mode exits 0 without blocking PR.",
            returncode,
        )
        return 0
    return returncode


if __name__ == "__main__":
    sys.exit(main())
