# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared result and CLI helpers for MatterGen Torch performance checks."""

import json
import logging
from dataclasses import asdict, dataclass

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerfResult:
    op: str
    shapes: dict
    config: dict
    dtype: str
    warmup: int
    iterations: int
    timing: str
    ms_per_call: float


def make_ragged_config(num_edges, kmax, rows, order, seed):
    return {
        "num_edges": num_edges,
        "kmax": kmax,
        "rows": rows,
        "order": order,
        "seed": seed,
    }


def add_perf_options(parser):
    parser.add_argument("--perf", action="store_true", help="run resident-input timing")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)


def parse_perf_args(parser):
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be nonnegative and --iterations must be positive")
    return args


def log_perf(result):
    LOGGER.info("%s", json.dumps(asdict(result), sort_keys=True))
