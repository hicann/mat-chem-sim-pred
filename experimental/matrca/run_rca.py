# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Command-line entry: root-cause analysis for any material domain pack.

Examples:
    python run_rca.py --domain domains/rubber_ssbr_silica.yaml
    python run_rca.py --domain domains/aluminium_7xxx.yaml --device npu
    python run_rca.py --domain my_domain.yaml --data my_data.csv --output out
    python run_rca.py --domain domains/rubber_ssbr_silica.yaml --fast
"""
import argparse
import logging
import sys

from matrca.config import fast_overrides, load_config
from matrca.domain import load_domain
from matrca.io_utils import ensure_utf8_stdout, quiet_third_party_warnings, setup_console_logging
from matrca.pipeline import missing_outputs, run_pipeline
from matrca.validation import DataQualityError

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    """CLI arguments."""
    ap = argparse.ArgumentParser(description="Material performance root-cause analysis (Ascend NPU / GPU / CPU)")
    ap.add_argument("--domain", required=True, help="domain pack YAML (features, target, priors, constraints)")
    ap.add_argument("--data", default=None, help="CSV with the domain's feature and target columns")
    ap.add_argument("--config", default=None, help="run configuration YAML (budgets, model)")
    ap.add_argument("--output", default=None, help="output directory (default ./output)")
    ap.add_argument("--device", default=None, choices=["auto", "npu", "cuda", "cpu"])
    ap.add_argument("--arch", default=None, choices=["mlp", "ft_transformer"])
    ap.add_argument("--history", default=None, help="CSV feature,validated of past confirmed root causes")
    ap.add_argument("--report-format", default=None,
                    help="comma-separated report exports: md,html,json (empty string disables)")
    ap.add_argument("--allow-quality-errors", action="store_true",
                    help="continue even if the data-quality check reports errors")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="reduced budgets for smoke tests")
    return ap.parse_args(argv)


def build_overrides(args):
    """Translate CLI flags into a nested config-override dict."""
    ov = fast_overrides() if args.fast else {}
    model_ov = ov.setdefault("model", {})
    data_ov = ov.setdefault("data", {})
    report_ov = ov.setdefault("report", {})
    if args.data:
        data_ov["path"] = args.data
    if args.device:
        model_ov["device"] = args.device
    if args.arch:
        model_ov["arch"] = args.arch
    if args.history:
        report_ov["history_file"] = args.history
    if args.output:
        ov["output_dir"] = args.output
    if args.seed is not None:
        ov["seed"] = args.seed
    if args.report_format is not None:
        report_ov["formats"] = [f for f in args.report_format.split(",") if f.strip()]
    if args.allow_quality_errors:
        data_ov["stop_on_quality_errors"] = False
    return ov


def main(argv=None):
    """Run the analysis; exit code 0 when every expected output was written."""
    ensure_utf8_stdout()
    setup_console_logging()
    quiet_third_party_warnings()
    args = parse_args(argv)
    ov = build_overrides(args)
    try:
        domain = load_domain(args.domain)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.error(f"Invalid domain pack {args.domain}: {type(exc).__name__}: {exc}")
        return 2
    try:
        result = run_pipeline(domain, load_config(args.config, ov))
    except DataQualityError as exc:
        logger.error(exc)
        logger.error("Fix the data or rerun with --allow-quality-errors (see data_quality.csv).")
        return 3
    missing = missing_outputs(result["output_dir"])
    if missing:
        logger.error(f"Missing outputs: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
