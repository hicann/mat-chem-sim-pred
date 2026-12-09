# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Online inference: predict the target property for new recipes with a saved surrogate.

    python infer.py --model output/model.pt --data new_recipes.csv --output predictions.csv
"""
import argparse
import logging
import sys

import pandas as pd

from matrca.io_utils import ensure_utf8_stdout, quiet_third_party_warnings, setup_console_logging
from matrca.model import TabularSurrogate

logger = logging.getLogger(__name__)


def main(argv=None):
    """Load model.pt, encode categorical columns with the training categories, predict."""
    ensure_utf8_stdout()
    setup_console_logging()
    quiet_third_party_warnings()
    ap = argparse.ArgumentParser(description="Predict with a saved MatRCA surrogate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    args = ap.parse_args(argv)

    model = TabularSurrogate.load(args.model, device=args.device)
    df = pd.read_csv(args.data, encoding="utf-8-sig")
    missing = [f for f in model.feature_names if f not in df.columns]
    if missing:
        logger.error(f"Input is missing columns: {missing}")
        return 1
    x = df[model.feature_names].copy()
    for name, classes in model.categories.items():
        mapping = {v: i for i, v in enumerate(classes)}
        labels = x[name].astype(str)
        unknown = sorted(set(labels) - set(mapping))
        if unknown:
            logger.error(f"Unknown categories in {name}: {unknown}; known: {classes}")
            return 1
        x[name] = labels.map(mapping)
    out = df.copy()
    out["predicted"] = model.predict(x.astype(float))
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    logger.info(f"device={model.device} rows={len(out)} mean_pred={out['predicted'].mean():.3f} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
