#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
from pathlib import Path


COMMON_DIR = Path(__file__).resolve().parents[2] / "common"
sys.path.insert(0, str(COMMON_DIR))

from pid_fopdt_batch_rollout_reference import (
    make_fopdt_batch_rollout_case,
    fopdt_batch_rollout_score,
)
from pid_rollout_test_utils import check_rollout_prefers_control, check_rollout_shape_and_sanity


def test_fopdt_batch_rollout_shape_and_sanity():
    check_rollout_shape_and_sanity(make_fopdt_batch_rollout_case, fopdt_batch_rollout_score)


def test_fopdt_batch_rollout_prefers_some_control_over_zero_gain():
    check_rollout_prefers_control(make_fopdt_batch_rollout_case, fopdt_batch_rollout_score)
