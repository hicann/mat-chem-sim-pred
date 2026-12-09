# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Console encoding and CSV output helpers."""
import io
import logging
import os
import sys
import warnings

import pandas as pd

logger = logging.getLogger(__name__)


def ensure_utf8_stdout():
    """Make Chinese log output safe on Windows consoles (GBK by default)."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


def setup_console_logging(level=logging.INFO):
    """Route the package's ``logging`` output to stdout as plain messages."""
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stdout, force=True)


def quiet_third_party_warnings():
    """Hide deprecation noise from shap / dowhy / dice-ml so the RCA log stays readable."""
    for category in (DeprecationWarning, PendingDeprecationWarning, FutureWarning):
        warnings.filterwarnings("ignore", category=category)


class OutputWriter:
    """Save DataFrames as UTF-8-BOM CSV (opens correctly in Excel) under one directory."""

    def __init__(self, out_dir):
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)

    def path(self, filename):
        """Absolute path of a file inside the output directory."""
        return os.path.join(self.out_dir, filename)

    def save(self, obj, filename, note="", index=True):
        """Write a DataFrame/Series and print a one-line confirmation."""
        target = self.path(filename)
        if isinstance(obj, pd.Series):
            obj.to_csv(target, header=True, encoding="utf-8-sig")
        else:
            obj.to_csv(target, index=index, encoding="utf-8-sig")
        logger.info(f"  [保存] {filename}  {note}")
        return target
