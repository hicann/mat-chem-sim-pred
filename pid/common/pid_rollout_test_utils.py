# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Assertions shared by the FOPDT, IPDT and SOPDT rollout tests."""

import numpy as np

from pid_rollout_reference_common import RESULT_NAMES


def check_rollout_shape_and_sanity(make_case, score_case):
    case = make_case(batch=4, candidates=8, sim_steps=64)
    results, best_idx = score_case(case)
    idx = {name: i for i, name in enumerate(RESULT_NAMES)}
    np.testing.assert_equal(results.shape, (4, len(RESULT_NAMES)))
    np.testing.assert_equal(best_idx.shape, (4,))
    np.testing.assert_equal(np.isfinite(results), True)
    np.testing.assert_equal(best_idx >= 0, True)
    np.testing.assert_array_less(best_idx, 8)
    for name in ("best_score", "best_iae", "best_ise", "best_overshoot"):
        np.testing.assert_equal(results[:, idx[name]] >= 0.0, True, err_msg=name)


def check_rollout_prefers_control(make_case, score_case):
    case = make_case(batch=1, candidates=3, sim_steps=96)
    case.kp[:] = np.array([0.0, 0.3, 0.8], dtype=np.float32)
    case.ki[:] = np.array([0.0, 0.03, 0.08], dtype=np.float32)
    case.kd[:] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    results, best_idx = score_case(case)
    np.testing.assert_equal(int(best_idx[0]) in (1, 2), True)
    np.testing.assert_array_less(0.0, results[0, 0])
