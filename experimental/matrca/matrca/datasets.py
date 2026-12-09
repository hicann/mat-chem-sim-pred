# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Synthetic demo data generators for the bundled domain packs.

They are simplified, hand-written approximations of textbook behaviour and
are only used for demonstrations and tests; real projects pass their own CSV.
"""
import numpy as np
import pandas as pd


def rubber_ssbr_silica(n=300, seed=42):
    """SSBR / silica tread compound → tensile strength (MPa)."""
    rng = np.random.RandomState(seed)
    ssbr = rng.uniform(60, 100, n)
    br_cb24 = np.clip(100 - ssbr + rng.uniform(-5, 5, n), 0, 40)
    sio2 = rng.uniform(55, 90, n)
    si69 = sio2 * rng.uniform(0.06, 0.13, n)
    tdae = rng.uniform(0, 35, n)
    oil_amount = tdae + rng.uniform(0, 10, n)
    zno = rng.uniform(2.0, 5.0, n)
    sa = rng.uniform(1.0, 3.0, n)
    ppd6 = rng.uniform(1.0, 3.0, n)
    tmq = rng.uniform(0.5, 2.0, n)
    paraffin = rng.uniform(0.5, 2.0, n)
    cb_n375 = rng.uniform(0, 20, n)
    cud = rng.uniform(0.5, 2.5, n)
    ns = rng.uniform(1.0, 3.0, n)
    sulfur = rng.uniform(1.0, 2.5, n)
    styrene = rng.uniform(20, 40, n)
    vinyl = rng.uniform(30, 65, n)
    oil_type = rng.choice(["TDAE", "RAE", "MES", "SRAE"], n)
    structure_type = rng.choice(["linear", "branched", "star"], n, p=[0.5, 0.3, 0.2])
    func_type = rng.choice(["non-functionalized", "end-functionalized", "in-chain-functionalized"],
                           n, p=[0.4, 0.35, 0.25])

    coupling_ratio = si69 / np.clip(sio2, 1, None)
    coupling_score = np.where(coupling_ratio < 0.10, coupling_ratio / 0.10,
                              1.0 - 0.5 * (coupling_ratio - 0.10) / 0.03)
    coupling_score = np.clip(coupling_score, 0.3, 1.2)
    crosslink = sulfur * (ns * 0.6 + cud * 0.4) / (1 + 0.1 * zno)
    func_map = {"non-functionalized": 0.0, "end-functionalized": 2.5, "in-chain-functionalized": 1.5}
    struct_map = {"linear": 0.0, "branched": 0.8, "star": 1.2}
    oil_map = {"TDAE": 0.0, "RAE": -0.3, "MES": 0.5, "SRAE": 0.2}
    tensile = np.clip(
        18.0 + 4.0 * coupling_score + 2.5 * crosslink
        - 0.04 * (oil_amount * 0.6 + tdae * 0.4) + 0.025 * cb_n375
        - 0.015 * (vinyl - 45) + 0.02 * (styrene - 30)
        + np.array([func_map.get(f, 0.0) for f in func_type])
        + np.array([struct_map.get(s, 0.0) for s in structure_type])
        + np.array([oil_map.get(o, 0.0) for o in oil_type])
        + rng.randn(n) * 1.2,
        12, 32)
    return pd.DataFrame({
        "Oil_amount": oil_amount, "SSBR": ssbr, "BR_CB24": br_cb24, "SiO2_1165MP": sio2,
        "Si69": si69, "TDAE": tdae, "ZnO": zno, "SA": sa, "PPD6": ppd6, "TMQ": tmq,
        "Paraffin": paraffin, "CB_N375": cb_n375, "CuD": cud, "NS": ns, "S": sulfur,
        "Styrene": styrene, "Vinyl": vinyl, "Oil_type": oil_type,
        "Structure_type": structure_type, "Functionalization_type": func_type,
        "Tensile": tensile,
    })


def aluminium_7xxx(n=400, seed=42):
    """7xxx-series Al-Zn-Mg-Cu alloy: composition (wt%) + heat treatment → yield strength (MPa)."""
    rng = np.random.RandomState(seed)
    zn = rng.uniform(4.0, 8.0, n)
    mg = rng.uniform(1.0, 3.0, n)
    cu = rng.uniform(1.0, 2.5, n)
    zr = rng.uniform(0.05, 0.20, n)
    fe = rng.uniform(0.05, 0.40, n)
    si = rng.uniform(0.05, 0.30, n)
    al = 100.0 - (zn + mg + cu + zr + fe + si)
    sol_t = rng.uniform(460, 490, n)
    age_t = rng.uniform(110, 160, n)
    age_h = rng.uniform(4, 30, n)
    quench = rng.choice(["water", "polymer", "air"], n, p=[0.5, 0.3, 0.2])

    precip = 0.6 * zn * mg                       # η' (MgZn2) precipitation strengthening
    aging = 60.0 * np.exp(-((age_t - 125) / 15) ** 2) * (1 - np.exp(-age_h / 8))
    over_aging = -1.5 * np.clip(age_t - 140, 0, None) * age_h / 10
    quench_eff = np.array([{"water": 0.0, "polymer": -25.0, "air": -90.0}[q] for q in quench])
    yield_strength = (
        250 + 18 * zn + 40 * mg + 22 * cu + 200 * zr - 150 * fe - 90 * si + 8 * precip
        + aging + over_aging + quench_eff + 1.2 * (sol_t - 460) + rng.randn(n) * 12)
    return pd.DataFrame({
        "Zn": zn, "Mg": mg, "Cu": cu, "Zr": zr, "Fe": fe, "Si": si, "Al": al,
        "solution_temp": sol_t, "aging_temp": age_t, "aging_time": age_h,
        "quench_medium": quench, "yield_strength": yield_strength,
    })


def epoxy_cfrp(n=360, seed=42):
    """Carbon-fibre / epoxy laminate → interlaminar shear strength ILSS (MPa).

    Contains a mediator: cure pressure and cure cycle act on ILSS partly through
    the void content, a structure-tier variable measured after curing.
    """
    rng = np.random.RandomState(seed)
    resin = rng.choice(["DGEBA", "TGDDM", "novolac"], n, p=[0.5, 0.3, 0.2])
    fiber_vf = rng.uniform(50, 65, n)
    hardener_ratio = rng.uniform(0.8, 1.2, n)
    accelerator = rng.uniform(0.0, 2.0, n)
    sizing = rng.uniform(0.2, 1.5, n)
    cure_temp = rng.uniform(120, 200, n)
    cure_time = rng.uniform(1.0, 6.0, n)
    cure_pressure = rng.uniform(0.3, 0.8, n)
    postcure_temp = rng.uniform(150, 220, n)

    # Void content falls with pressure and a long enough dwell; high Vf makes impregnation harder.
    void = np.clip(4.5 - 4.0 * cure_pressure - 0.15 * cure_time + 0.04 * (fiber_vf - 55)
                   + rng.randn(n) * 0.3, 0.2, 5.0)
    # Degree of cure: Arrhenius-like saturation in temperature and time, best at stoichiometry.
    cure_degree = (1 - np.exp(-cure_time * np.exp((cure_temp - 160) / 25)))
    cure_degree *= 1 - 1.5 * (hardener_ratio - 1.0) ** 2
    resin_eff = np.array([{"DGEBA": 0.0, "TGDDM": 6.0, "novolac": 3.0}[r] for r in resin])
    ilss = (40 + 25 * cure_degree - 4.0 * void + 3.0 * sizing + 0.6 * accelerator
            - 0.25 * np.abs(fiber_vf - 58) + 0.03 * (postcure_temp - 150) + resin_eff
            + rng.randn(n) * 2.0)
    return pd.DataFrame({
        "resin_system": resin, "fiber_vf": fiber_vf, "hardener_ratio": hardener_ratio,
        "accelerator": accelerator, "sizing_content": sizing, "cure_temp": cure_temp,
        "cure_time": cure_time, "cure_pressure": cure_pressure, "postcure_temp": postcure_temp,
        "void_content": void, "ILSS": ilss,
    })


GENERATORS = {"rubber_ssbr_silica": rubber_ssbr_silica, "aluminium_7xxx": aluminium_7xxx,
              "epoxy_cfrp": epoxy_cfrp}


def generate(name, n, seed=42):
    """Generate demo data with the generator registered under ``name``."""
    if name not in GENERATORS:
        raise KeyError(f"Unknown synthetic generator {name!r}; available: {sorted(GENERATORS)}")
    return GENERATORS[name](n=n, seed=seed)
