#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FOPDT full-chain E2E: fit -> tuning_rule -> fopdt_rollout -> performance_metrics.

CPU golden uses the operators' own reference modules. The NPU path runs the real
operators (aclnn) via e2e_runner. Host "glue" between stages (best_idx->(T,L),
lambda choice, rule->candidate reshape, winner->pv simulation) is identical for
both paths, so each stage comparison isolates the operator itself.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import numpy as np

COMMON = os.environ.get(
    "PID_COMMON",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"),
)
sys.path.insert(0, COMMON)

import pid_basis_gemm_reference as fitref
import pid_tuning_rule_batch_reference as tuneref
import pid_fopdt_closed_loop_reference as rollref
import pid_control_performance_reference as perfref

RUNNER = os.environ["E2E_RUNNER"]
WORK = os.environ.get("E2E_WORK", "/tmp/e2e_work")
os.makedirs(WORK, exist_ok=True)

# ---- problem size (minimal but real) ----
B = 8            # loops identified/tuned in batch
N_FIT = 256      # samples per identification window
M = 65           # candidate models in the fit grid
SIM = 512        # closed-loop rollout / pv horizon
DT = 1.0


def w(name, arr, dtype):
    np.asarray(arr, dtype=dtype).tofile(os.path.join(WORK, name))


def r(name, dtype, count):
    return np.fromfile(os.path.join(WORK, name), dtype=dtype, count=count)


def run_stage(logger, stage, *dims):
    cmd = [RUNNER, stage, WORK] + [str(d) for d in dims]
    try:
        res = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as error:
        logger.error("[runner %s] FAILED rc=%d\n%s\n%s", stage, error.returncode, error.stdout, error.stderr)
        raise
    logger.info("[runner %s] %s", stage, res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "ok")


def errs(npu, cpu):
    npu = np.asarray(npu, dtype=np.float64).ravel()
    cpu = np.asarray(cpu, dtype=np.float64).ravel()
    abs_err = np.abs(npu - cpu)
    rel = abs_err / (np.abs(cpu) + 1e-9)
    return float(abs_err.max()), float(rel.max())


def fopdt_grid_tl(c):
    """Reconstruct (T, L_time) for FOPDT candidate index c (mirror of fit reference)."""
    truth_index = M // 2
    truth_t1, truth_l = 18.0, 4.0
    a = (c % 17) - 8.0
    d = (c // 17) % 13
    t1 = max(1.0, truth_t1 * (1.0 + 0.03 * a))
    delay = max(0.0, truth_l + d - 6.0)
    if c == truth_index:
        t1, delay = truth_t1, truth_l
    return float(t1), float(delay)


RULE = ("ZN", "IMC", "CC")


def simulate_pv(a, b, delay, y0, sp, kp, ki, kd, steps):
    delay = max(0, int(delay))
    dl = min(delay + 1, 128)
    u_hist = [0.0] * dl
    y = float(y0)
    integral = 0.0
    prev_error = float(sp) - y
    pv = np.zeros(steps, dtype=np.float32)
    for k in range(steps):
        error = float(sp) - y
        integral += error * DT
        derivative = (error - prev_error) / max(DT, 1e-6)
        u = kp * error + ki * integral + kd * derivative
        u = min(max(u, -10.0), 10.0)
        delayed = u_hist[0]
        if dl > 1:
            u_hist[:-1] = u_hist[1:]
        u_hist[-1] = u
        y = a * y + b * delayed
        pv[k] = y
        prev_error = error
    return pv


def identify_model(logger, report):
    """Compare candidate fits and recover the identified model."""
    case = fitref.make_basis_gemm_case("FOPDT", batch=B, n=N_FIT, candidates=M)
    dot = (case.y_centered @ case.basis_t).astype(np.float32)
    cpu_sse, cpu_k, cpu_idx = fitref.reduce_best(dot, case.basis_norm, case.y_energy)

    w("dot.bin", dot, np.float32)
    w("basis_norm.bin", case.basis_norm, np.float32)
    w("y_energy.bin", case.y_energy, np.float32)
    run_stage(logger, "fit", B, M)
    r("fit_best_sse.bin", np.float32, B)
    npu_k = r("fit_best_k.bin", np.float32, B)
    npu_idx = r("fit_best_idx.bin", np.int32, B)

    ae_k, re_k = errs(npu_k, cpu_k)
    idx_diff = int(np.sum(npu_idx != cpu_idx))
    report["stages"]["1_fit"] = {
        "best_k_max_abs": ae_k, "best_k_max_rel": re_k, "best_idx_diff": idx_diff,
        "cpu_truth_index": int(M // 2), "npu_idx": npu_idx.tolist(),
    }

    gain = npu_k.astype(np.float32)
    time_constant = np.array([fopdt_grid_tl(int(i))[0] for i in npu_idx], dtype=np.float32)
    dead_time = np.array([fopdt_grid_tl(int(i))[1] for i in npu_idx], dtype=np.float32)
    return gain, time_constant, dead_time


def tune_model(logger, report, model):
    """Run the tuning rules on the identified model."""
    gain, time_constant, dead_time = model
    ident_lambda = np.maximum(dead_time, 0.5 * time_constant).astype(np.float32)
    cpu_tune = tuneref.tuning_rule_batch(gain, time_constant, dead_time, ident_lambda)
    cpu_pid = cpu_tune.pid_params      # [B,3,3]
    cpu_diag = cpu_tune.diagnostics    # [B,3,4]

    w("tune_K.bin", gain, np.float32)
    w("tune_T.bin", time_constant, np.float32)
    w("tune_L.bin", dead_time, np.float32)
    w("tune_lambda.bin", ident_lambda, np.float32)
    run_stage(logger, "tuning", B)
    npu_pid = r("tune_pid.bin", np.float32, B * 9).reshape(B, 3, 3)
    npu_diag = r("tune_diag.bin", np.float32, B * 12).reshape(B, 3, 4)

    ae_pid, re_pid = errs(npu_pid, cpu_pid)
    ae_diag, re_diag = errs(npu_diag, cpu_diag)
    report["stages"]["2_tuning"] = {
        "pid_max_abs": ae_pid, "pid_max_rel": re_pid,
        "diag_max_abs": ae_diag, "diag_max_rel": re_diag,
    }
    return npu_pid


def score_candidates(logger, report, model, npu_pid):
    """Score each loop independently against its three tuning rules."""
    gain, time_constant, dead_time = model
    roll_rows_npu = np.zeros((B, 8), dtype=np.float32)
    roll_idx_npu = np.zeros(B, dtype=np.int32)
    roll_rows_cpu = np.zeros((B, 8), dtype=np.float32)
    roll_idx_cpu = np.zeros(B, dtype=np.int32)

    for batch_index in range(B):
        a_coef = np.array([np.exp(-DT / time_constant[batch_index])], dtype=np.float32)
        b_coef = np.array([gain[batch_index] * (1.0 - a_coef[0])], dtype=np.float32)
        rollout_delay = np.array([int(round(dead_time[batch_index] / DT))], dtype=np.int32)
        initial_value = np.array([0.0], dtype=np.float32)
        setpoint = np.array([1.0], dtype=np.float32)
        candidate_kp = npu_pid[batch_index, :, 0].astype(np.float32).copy()
        candidate_ki = npu_pid[batch_index, :, 1].astype(np.float32).copy()
        candidate_kd = npu_pid[batch_index, :, 2].astype(np.float32).copy()

        # CPU golden via reference (same model + candidates)
        rc = rollref.FopdtClosedLoopCase(
            a_coef, b_coef, rollout_delay, initial_value, setpoint,
            candidate_kp, candidate_ki, candidate_kd, DT, SIM,
        )
        cres, cidx = rollref.fopdt_closed_loop_score(rc)
        roll_rows_cpu[batch_index] = cres[0]
        roll_idx_cpu[batch_index] = cidx[0]

        # NPU
        w("roll_a.bin", a_coef, np.float32)
        w("roll_b.bin", b_coef, np.float32)
        w("roll_delay.bin", rollout_delay, np.int32)
        w("roll_y0.bin", initial_value, np.float32)
        w("roll_sp.bin", setpoint, np.float32)
        w("roll_kp.bin", candidate_kp, np.float32)
        w("roll_ki.bin", candidate_ki, np.float32)
        w("roll_kd.bin", candidate_kd, np.float32)
        run_stage(logger, "rollout", 1, 3, SIM, 3)
        roll_rows_npu[batch_index] = r("roll_best_result.bin", np.float32, 8)
        roll_idx_npu[batch_index] = r("roll_best_idx.bin", np.int32, 1)[0]

    ae_roll, re_roll = errs(roll_rows_npu[:, 0], roll_rows_cpu[:, 0])  # best_score
    ae_pidsel, re_pidsel = errs(roll_rows_npu[:, 1:4], roll_rows_cpu[:, 1:4])  # best kp/ki/kd
    report["stages"]["3_rollout"] = {
        "best_score_max_abs": ae_roll, "best_score_max_rel": re_roll,
        "best_pid_max_abs": ae_pidsel, "best_pid_max_rel": re_pidsel,
        "best_idx_diff": int(np.sum(roll_idx_npu != roll_idx_cpu)),
        "npu_winning_rule": roll_idx_npu.tolist(), "cpu_winning_rule": roll_idx_cpu.tolist(),
    }
    return roll_rows_npu, roll_idx_npu


def simulate_winners(model, roll_rows_npu):
    """Generate the process outputs for the winning controllers."""
    gain, time_constant, dead_time = model
    pv_trajectory = np.zeros((B, SIM), dtype=np.float32)
    for batch_index in range(B):
        a_coef = float(np.exp(-DT / time_constant[batch_index]))
        b_coef = float(gain[batch_index] * (1.0 - a_coef))
        delay_samples = int(round(dead_time[batch_index] / DT))
        win_kp, win_ki, win_kd = roll_rows_npu[batch_index, 1:4]
        pv_trajectory[batch_index] = simulate_pv(
            a_coef, b_coef, delay_samples, 0.0, 1.0, win_kp, win_ki, win_kd, SIM,
        )
    return pv_trajectory


def measure_performance(logger, report, pv_trajectory):
    """Compare the final controller performance metrics."""
    sp_arr = np.ones((B, SIM), dtype=np.float32)
    lsl = np.full(B, 0.9, dtype=np.float32)
    usl = np.full(B, 1.1, dtype=np.float32)
    mvv = np.full(B, 0.0, dtype=np.float32)
    cpu_metrics = perfref.control_performance_metrics(pv_trajectory, sp_arr, lsl, usl, mvv,
                                                      sample_interval=1.0, settle_band=0.1)

    w("perf_pv.bin", pv_trajectory, np.float32)
    w("perf_sp.bin", sp_arr, np.float32)
    w("perf_lsl.bin", lsl, np.float32)
    w("perf_usl.bin", usl, np.float32)
    w("perf_mvv.bin", mvv, np.float32)
    run_stage(logger, "metrics", B, SIM)
    npu_metrics = r("perf_metrics.bin", np.float32, B * 20).reshape(B, 20)

    ae_m, re_m = errs(npu_metrics, cpu_metrics)
    report["stages"]["4_metrics"] = {"metrics_max_abs": ae_m, "metrics_max_rel": re_m}


def write_report(logger, report, model, roll_rows_npu, roll_idx_npu):
    """Write the stage comparison report."""
    gain, time_constant, dead_time = model
    tune = report["stages"]["2_tuning"]
    rollout = report["stages"]["3_rollout"]
    metrics = report["stages"]["4_metrics"]
    logger.info("\n================ FOPDT FULL-CHAIN E2E (NPU vs CPU golden) ================")
    logger.info(f"config: B={B} loops, fit N={N_FIT} M={M} candidates, rollout/pv SIM={SIM}\n")
    logger.info("Stage 1  fit       : best_k abs=%.3e rel=%.3e | best_idx_diff=%d (truth_index=%d)"
          % (report["stages"]["1_fit"]["best_k_max_abs"], report["stages"]["1_fit"]["best_k_max_rel"],
             report["stages"]["1_fit"]["best_idx_diff"], M // 2))
    logger.info("Stage 2  tuning    : pid abs=%.3e rel=%.3e | diag abs=%.3e rel=%.3e"
          % (tune["pid_max_abs"], tune["pid_max_rel"], tune["diag_max_abs"], tune["diag_max_rel"]))
    logger.info("Stage 3  rollout   : best_score abs=%.3e rel=%.3e | best_pid abs=%.3e rel=%.3e | rule_diff=%d"
          % (rollout["best_score_max_abs"], rollout["best_score_max_rel"], rollout["best_pid_max_abs"],
             rollout["best_pid_max_rel"], rollout["best_idx_diff"]))
    logger.info("Stage 4  metrics   : metrics abs=%.3e rel=%.3e (20 indicators x %d loops)"
          % (metrics["metrics_max_abs"], metrics["metrics_max_rel"], B))
    logger.info("\nidentified model (NPU fit): K=%s" % np.round(gain, 4).tolist())
    logger.info("                           T=%s L=%s" % (time_constant.tolist(), dead_time.tolist()))
    logger.info("winning rule per loop (NPU): %s"
          % [RULE[i] for i in roll_idx_npu.tolist()])
    logger.info("final best PID per loop (NPU): kp=%s" % np.round(roll_rows_npu[:, 1], 4).tolist())
    logger.info("==========================================================================")

    with open(os.path.join(WORK, "e2e_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    logger.info("report json -> %s/e2e_report.json" % WORK)


def main():
    logger = logging.Logger(__name__)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)
    report = {"config": {"B": B, "N_FIT": N_FIT, "M": M, "SIM": SIM}, "stages": {}}
    try:
        model = identify_model(logger, report)
        npu_pid = tune_model(logger, report, model)
        roll_rows_npu, roll_idx_npu = score_candidates(logger, report, model, npu_pid)
        pv_trajectory = simulate_winners(model, roll_rows_npu)
        measure_performance(logger, report, pv_trajectory)
    except subprocess.CalledProcessError:
        return 5
    write_report(logger, report, model, roll_rows_npu, roll_idx_npu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
