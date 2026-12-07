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
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from adapter_test_utils import FakeTensor, load_adapter  # noqa: E402

_ADAPTER = load_adapter(Path(__file__).resolve().parents[1], "reformer_lsh_bucket_sort_adapter")
dispatch = _ADAPTER.dispatch
supports_custom = _ADAPTER.supports_custom


class AdapterTest(unittest.TestCase):
    def test_supported_uses_custom(self):
        tensor = FakeTensor((2, 8), "torch.int64")
        self.assertTrue(supports_custom(tensor, 4, 3))
        selected = dispatch(
            tensor,
            4,
            3,
            custom_call=lambda *unused: "custom",
            fallback=lambda *unused: "fallback",
        )
        self.assertEqual(selected, "custom")

    def test_unsupported_uses_fallback(self):
        bad = FakeTensor((2, 8), "torch.int32")
        self.assertFalse(supports_custom(bad, 4, 3))
        selected = dispatch(
            bad,
            4,
            3,
            custom_call=lambda *unused: "custom",
            fallback=lambda *unused: "fallback",
        )
        self.assertEqual(selected, "fallback")

    def test_oversized_dimension_uses_fallback(self):
        oversized = FakeTensor(((1 << 32), 8), "torch.int64")
        self.assertFalse(supports_custom(oversized, 4, 3))
        oversized_length = FakeTensor((1, (1 << 31)), "torch.int64")
        self.assertFalse(supports_custom(oversized_length, 4, 3))


if __name__ == "__main__":
    unittest.main()
