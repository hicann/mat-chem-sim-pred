# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared ctypes loading for direct graph and geometry ACLNN operators."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple


def load_host_library(
    build_dir, host_name, kernel_pattern, *, missing_host_message=None
):
    """Load CANN, optional kernels, and the operator host library in dependency order."""
    build = Path(build_dir)
    if (build / "build").is_dir():
        build = build / "build"
    toolkit = Path(
        os.environ.get(
            "ASCEND_CANN_PACKAGE_PATH",
            os.environ.get(
                "ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest"
            ),
        )
    )
    ascendcl = toolkit / "lib64" / "libascendcl.so"
    if ascendcl.exists():
        ctypes.CDLL(str(ascendcl), mode=ctypes.RTLD_GLOBAL)
    for directory in (build / "lib", build):
        for library in directory.glob(kernel_pattern):
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    candidates = (build / host_name, build / "lib" / host_name)
    for candidate in candidates:
        if candidate.exists():
            return ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
    if missing_host_message is None:
        missing_host_message = "cannot find {host_name} under {build}"
    raise FileNotFoundError(
        missing_host_message.format(host_name=host_name, build=build)
    )


class AclnnOperator(NamedTuple):
    query: Callable[..., int]
    operation: Callable[..., int]


def load_tensor_operator(
    build_dir, host_name, symbol, *, workspace_dimensions, tensors, dimensions,
    scalar_types=(), missing_host_message=None,
) -> AclnnOperator:
    """Load an ACLNN operator and declare its workspace query and launch signatures."""
    library = load_host_library(
        build_dir, host_name, "lib*_kernel*.so", missing_host_message=missing_host_message
    )
    query = getattr(library, f"{symbol}GetWorkspaceSize")
    query.argtypes = [ctypes.c_int64] * workspace_dimensions
    query.restype = ctypes.c_uint64
    operation = getattr(library, symbol)
    operation.argtypes = (
        [ctypes.c_void_p] * tensors + [ctypes.c_int64] * dimensions + list(scalar_types)
        + [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    )
    operation.restype = ctypes.c_int32
    return AclnnOperator(query, operation)


@dataclass
class TensorOperatorBinding:
    """Keep the configuration and loaded functions of one direct ACLNN binding."""

    host_name: str
    symbol: str
    workspace_dimensions: int
    tensors: int
    dimensions: int
    scalar_types: tuple[type, ...] = ()
    missing_host_message: str | None = None
    runtime: AclnnOperator | None = field(default=None, init=False)

    def configure(self, build_dir) -> None:
        self.runtime = load_tensor_operator(
            build_dir, self.host_name, self.symbol,
            workspace_dimensions=self.workspace_dimensions,
            tensors=self.tensors, dimensions=self.dimensions,
            scalar_types=self.scalar_types, missing_host_message=self.missing_host_message,
        )
