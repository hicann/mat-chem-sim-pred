# Copyright (c) 2026 MACE-OFF Ascend contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Minimal NPU smoke for mace_sc_bwd using synthetic sparse tables."""

import importlib.util
import logging
from pathlib import Path
import sys

import torch

LOGGER = logging.getLogger(__name__)


def main() -> int:
    op_root = Path(__file__).resolve().parent.parent
    script = op_root / "scripts" / "test_torch.py"
    spec = importlib.util.spec_from_file_location("mace_sc_bwd_smoke", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    u3p, u2p, u1, tables = module.make_random_tables(7)
    n = 8
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(n, 96, 16, generator=generator).to("npu")
    z1 = torch.randn(n, 23, 96, generator=generator).to("npu")
    z2 = torch.randn(n, 4, 96, generator=generator).to("npu")
    z3 = torch.randn(n, 96, generator=generator).to("npu")
    go = torch.randn(n, 96, generator=generator).to("npu")
    pack = {"u3p": u3p, "u2p": u2p}
    case = module.CaseData.from_pack((go, x, z1, z2, z3), u1.to("npu"), pack, tables)
    ok, _ = module.check_case("minimal-smoke", case, fp64=True)
    if not ok:
        return 1
    LOGGER.info("mace_sc_bwd smoke: PASS")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
