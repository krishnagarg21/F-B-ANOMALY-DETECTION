"""
Synthetic F&B process dataset generator
Creates realistic multivariate time-series with equipment factors and labeled anomalies.

Outputs:
- data/fnb_timeseries.csv : per-timestamp records across batches
- data/fnb_batches.csv    : per-batch rollups with final quality

Run:
    python generate_dataset.py

Python 3.9+ recommended (tested on 3.13 too).
"""

from __future__ import annotations
import os
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

RNG_SEED = 42
np.random.seed(RNG_SEED)
random.seed(RNG_SEED)

# ------------------------------
# Config knobs
# ------------------------------
N_BATCHES = 120        # number of batches (each batch is a production run)
ROWS_PER_BATCH = 120   # time points per batch (~2 hours @ 1-min intervals)
FREQ_MINUTES = 1
ANOMALY_BATCH_FRACTION = 0.25  # ~25% of batches contain some anomaly
ROW_LEVEL_ANOM_FRACTION = 0.06 # ~6% of total rows anomalous

RECIPE_TYPES = ["WhiteBread", "WholeWheat", "SweetBun", "Flatbread"]
SHIFTS = ["A", "B", "C"]

# ------------------------------
# Helper structures
# ------------------------------
@dataclass
class BatchContext:
    batch_id: int
    recipe: str
    shift: str
    ambient_temp_c: float
    time_since_maint_hr: float
    flour_kg: float
    water_kg: float
    sugar_kg: float
    yeast_kg: float
    salt_kg: float
    oil_kg: float
    target_moisture: float

# ------------------------------
# Utils
# ------------------------------
def normal_clip(mu: float, sigma: float, low: float, high: float, size=None) -> np.ndarray:
    out = np.random.normal(mu, sigma, size=size)
    return np.clip(out, low, high)

def triangular_noise(low: float, mode: float, high: float, size=None) -> np.ndarray:
    return np.random.triangular(low, mode, high, size=size)

def choose_weighted(items: List[str], probs: List[float]) -> str:
    return random.choices(items, weights=probs, k=1)[0]

def make_time_index(n_rows: int, start_ts: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start=start_ts, periods=n_rows, freq=f"{FREQ_MINUTES}min")

# ------------------------------
# Core generators
# ------------------------------
def make_batch_context(batch_id: int) -> BatchContext:
    recipe = choose_weighted(RECIPE_TYPES, [0.35, 0.25, 0.20, 0.20])
    shift = choose_weighted(SHIFTS, [0.4, 0.35, 0.25])
    ambient_temp_c = float(normal_clip(24, 3, 16, 34, 1)[0])
    time_since_maint_hr = float(normal_clip(48, 18, 0, 200, 1)[0])

    # recipe-dependent raw material targets (kg)
    base = {
        "WhiteBread": dict(flour=50, water=30, sugar=3, yeast=1.5, salt=1, oil=2.5, moisture=0.44),
        "WholeWheat": dict(flour=50, water=32, sugar=2, yeast=1.6, salt=1, oil=2.0, moisture=0.46),
        "SweetBun":   dict(flour=40, water=24, sugar=8, yeast=1.8, salt=0.8, oil=4.0, moisture=0.40),
        "Flatbread":  dict(flour=45, water=26, sugar=1, yeast=1.2, salt=1.2, oil=1.5, moisture=0.38),
    }[recipe]

    # small batch-to-batch variation
    flour_kg = float(normal_clip(base["flour"], 0.8, base["flour"]*0.96, base["flour"]*1.04, 1)[0])
    water_kg = float(normal_clip(base["water"], 0.7, base["water"]*0.95, base["water"]*1.05, 1)[0])
    sugar_kg = float(normal_clip(base["sugar"], 0.3, 0, base["sugar"]*1.1, 1)[0])
    yeast_kg = float(normal_clip(base["yeast"], 0.15, 0, base["yeast"]*1.15, 1)[0])
    salt_kg  = float(normal_clip(base["salt"], 0.1, 0, base["salt"]*1.1, 1)[0])
    oil_kg   = float(normal_clip(base["oil"], 0.2, 0, base["oil"]*1.2, 1)[0])

    return BatchContext(
        batch_id=batch_id,
        recipe=recipe,
        shift=shift,
        ambient_temp_c=ambient_temp_c,
        time_since_maint_hr=time_since_maint_hr,
        flour_kg=flour_kg,
        water_kg=water_kg,
        sugar_kg=sugar_kg,
        yeast_kg=yeast_kg,
        salt_kg=salt_kg,
        oil_kg=oil_kg,
        target_moisture=base["moisture"],
    )

def simulate_process_series(ctx: BatchContext, start_ts: pd.Timestamp) -> pd.DataFrame:
    """Simulate time series for one batch across mixing -> proofing -> baking."""
    n = ROWS_PER_BATCH
    t = np.arange(n)
    ts = make_time_index(n, start_ts)

    # Phase allocation (rough mins): mixing:25, proof:45, baking:35, cooldown/pack:15
    phases = np.select(
        [
            t < 25,
            (t >= 25) & (t < 70),
            (t >= 70) & (t < 105),
            t >= 105
        ],
        ["mix", "proof", "bake", "pack"],
        default="other"
    )

    # ---------- Equipment/process setpoints (vary by recipe)
    mix_speed_sp_rpm = {"WhiteBread": 90, "WholeWheat": 100, "SweetBun": 85, "Flatbread": 70}[ctx.recipe]
    mix_time_sp_min  = {"WhiteBread": 20, "WholeWheat": 22,  "SweetBun": 18,  "Flatbread": 15}[ctx.recipe]
    proof_temp_sp    = {"WhiteBread": 31, "WholeWheat": 32,  "SweetBun": 33,  "Flatbread": 30}[ctx.recipe]
    proof_hum_sp     = {"WhiteBread": 75, "WholeWheat": 78,  "SweetBun": 80,  "Flatbread": 70}[ctx.recipe]
    oven_z1_sp       = {"WhiteBread": 220, "WholeWheat": 225,"SweetBun": 205, "Flatbread": 260}[ctx.recipe]
    oven_z2_sp       = oven_z1_sp + (-5 if ctx.recipe=="SweetBun" else 0)
    oven_z3_sp       = oven_z1_sp - 10
    belt_sp_mpm      = {"WhiteBread": 2.1, "WholeWheat": 2.0, "SweetBun": 2.3, "Flatbread": 3.0}[ctx.recipe]

    # ---------- Actuals around setpoints with noise and phase dynamics
    mixer_speed_rpm = np.where(
        phases=="mix",
        normal_clip(mix_speed_sp_rpm, 4, mix_speed_sp_rpm*0.9, mix_speed_sp_rpm*1.1, n),
        np.zeros(n)
    )

    mixer_torque_nm = np.where(
        phases=="mix",
        normal_clip(40, 4, 25, 60, n) + 0.08 * mixer_speed_rpm,
        np.zeros(n)
    )

    mixing_time_elapsed = np.clip(t, 0, mix_time_sp_min)
    mixing_time_min = np.where(phases=="mix", mixing_time_elapsed, mix_time_sp_min)

    proof_temp_c = np.where(
        phases=="proof",
        normal_clip(proof_temp_sp + (ctx.ambient_temp_c-24)*0.15, 0.6, 26, 38, n),
        np.zeros(n)
    )

    proof_humidity = np.where(
        phases=="proof",
        normal_clip(proof_hum_sp, 2.5, 55, 90, n),
        np.zeros(n)
    )

    belt_speed_mpm = np.where(
        phases=="bake",
        normal_clip(belt_sp_mpm, 0.08, max(0.8, belt_sp_mpm*0.7), belt_sp_mpm*1.2, n),
        np.zeros(n)
    )

    oven_z1_c = np.where(phases=="bake", normal_clip(oven_z1_sp, 3.5, 160, 300, n), np.zeros(n))
    oven_z2_c = np.where(phases=="bake", normal_clip(oven_z2_sp, 3.0, 150, 300, n), np.zeros(n))
    oven_z3_c = np.where(phases=="bake", normal_clip(oven_z3_sp, 3.0, 140, 300, n), np.zeros(n))

    # Derived: dwell time (mins) ~ oven length / belt speed; here proportional inverse
    dwell_time_min = np.where(phases=="bake", np.clip(180 / np.maximum(belt_speed_mpm, 0.5), 15, 45), 0)

    # Generic utilities
    line_pressure_bar = normal_clip(2.0, 0.15, 1.2, 3.2, n) + (phases=="mix")*0.2
    line_pH = normal_clip(6.0, 0.15, 5.2, 6.8, n) + (ctx.recipe=="SweetBun")*0.1
    viscosity_cp = np.where(
        phases=="mix",
        normal_clip(3500, 250, 2000, 6000, n) + 6*(mixing_time_elapsed),
        normal_clip(2200, 180, 1500, 5000, n)
    )

    # Moisture drifts slightly in proofing/baking (evaporation)
    product_moisture = np.full(n, ctx.target_moisture)
    product_moisture = product_moisture - (phases=="bake") * triangular_noise(0.01, 0.015, 0.03, n)

    # Row-level quality proxy during bake: internal core temp (simple model)
    core_temp_c = np.where(
        phases=="bake",
        np.minimum(100, 25 + 0.9*oven_z1_c/3 + 0.6*oven_z2_c/3 + 0.4*oven_z3_c/3 - 0.35*dwell_time_min),
        0
    )

    df = pd.DataFrame({
        "timestamp": ts,
        "batch_id": ctx.batch_id,
        "recipe_type": ctx.recipe,
        "shift": ctx.shift,
        "ambient_temp_c": ctx.ambient_temp_c,
        "time_since_maint_hr": ctx.time_since_maint_hr,

        # raw materials (batch constants repeated per row for convenience)
        "flour_kg": ctx.flour_kg,
        "water_kg": ctx.water_kg,
        "sugar_kg": ctx.sugar_kg,
        "yeast_kg": ctx.yeast_kg,
        "salt_kg": ctx.salt_kg,
        "oil_kg": ctx.oil_kg,
        "target_moisture": ctx.target_moisture,

        # process phase
        "phase": phases,

        # mixer
        "mixer_speed_rpm": mixer_speed_rpm,
        "mixer_torque_nm": mixer_torque_nm,
        "mixing_time_min": mixing_time_min,

        # proofing
        "proof_temp_c": proof_temp_c,
        "proof_humidity_pct": proof_humidity,

        # oven/conveyor
        "belt_speed_mpm": belt_speed_mpm,
        "oven_z1_c": oven_z1_c,
        "oven_z2_c": oven_z2_c,
        "oven_z3_c": oven_z3_c,
        "dwell_time_min": dwell_time_min,

        # generic sensors
        "line_pressure_bar": line_pressure_bar,
        "line_pH": line_pH,
        "viscosity_cp": viscosity_cp,

        # product states
        "core_temp_c": core_temp_c,
        "product_moisture": product_moisture,
    })
    return df

# ------------------------------
# Anomaly injection
# ------------------------------
DEFECT_TYPES = [
    "raw_misweigh_water_high",
    "raw_misweigh_yeast_low",
    "undermix_low_speed",
    "overmix_high_time",
    "proof_humidity_low",
    "oven_z1_spike",
    "oven_z2_low",
    "belt_missync",
    "sensor_stuck_viscosity",
    "temp_drift_all_zones",
    "correlation_break_z1_high_z3_low",
]

def inject_batch_level_anomaly(df: pd.DataFrame, defect_type: str) -> pd.DataFrame:
    df = df.copy()
    mask = df["phase"] == "bake"
    mask_mix = df["phase"] == "mix"
    mask_proof = df["phase"] == "proof"

    if defect_type == "raw_misweigh_water_high":
        df["water_kg"] *= 1.08
        df.loc[mask, "product_moisture"] += 0.02

    elif defect_type == "raw_misweigh_yeast_low":
        df["yeast_kg"] *= 0.7
        # lower rise -> lower core temp proxy under same bake
        df.loc[mask, "core_temp_c"] -= 5

    elif defect_type == "undermix_low_speed":
        df.loc[mask_mix, "mixer_speed_rpm"] *= 0.75
        df.loc[mask_mix, "mixer_torque_nm"] *= 0.85

    elif defect_type == "overmix_high_time":
        df.loc[:, "mixing_time_min"] = np.where(df["phase"].eq("mix"),
                                                df["mixing_time_min"] * 1.4,
                                                df["mixing_time_min"])

    elif defect_type == "proof_humidity_low":
        df.loc[mask_proof, "proof_humidity_pct"] -= 12

    elif defect_type == "oven_z1_spike":
        df.loc[mask, "oven_z1_c"] += 30

    elif defect_type == "oven_z2_low":
        df.loc[mask, "oven_z2_c"] -= 25

    elif defect_type == "belt_missync":
        df.loc[mask, "belt_speed_mpm"] *= 0.7
        df.loc[mask, "dwell_time_min"] *= 1.3

    elif defect_type == "sensor_stuck_viscosity":
        # stuck-at typical mid value during mix
        stuck_val = float(df.loc[df["phase"]=="mix", "viscosity_cp"].median())
        df.loc[df["phase"]=="mix", "viscosity_cp"] = stuck_val

    elif defect_type == "temp_drift_all_zones":
        drift = np.linspace(0, -20, df.shape[0])
        df["oven_z1_c"] += drift
        df["oven_z2_c"] += drift
        df["oven_z3_c"] += drift

    elif defect_type == "correlation_break_z1_high_z3_low":
        df.loc[mask, "oven_z1_c"] += 20
        df.loc[mask, "oven_z3_c"] -= 15

    # recompute core temperature after oven changes
    mask = df["phase"] == "bake"
    df.loc[mask, "core_temp_c"] = np.minimum(
        100,
        25 + 0.9*df.loc[mask, "oven_z1_c"]/3 + 0.6*df.loc[mask, "oven_z2_c"]/3 + 0.4*df.loc[mask, "oven_z3_c"]/3
        - 0.35*df.loc[mask, "dwell_time_min"]
    )

    return df

def inject_row_level_noise(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Randomly mark some rows as anomalous using spikes/drifts."""
    df = df.copy()
    n = df.shape[0]
    n_row_anom = max(1, int(ROW_LEVEL_ANOM_FRACTION * n))
    idx = np.random.choice(df.index, size=n_row_anom, replace=False)
    reasons = pd.Series("", index=df.index, dtype=object)

    for i in idx:
        choice = random.choice(["spike_temp", "spike_humidity", "spike_pressure", "pH_outlier"])
        reasons.loc[i] = choice
        if choice == "spike_temp":
            df.loc[i, ["oven_z1_c", "oven_z2_c", "oven_z3_c"]] += np.random.uniform(20, 40)
        elif choice == "spike_humidity":
            df.loc[i, "proof_humidity_pct"] -= np.random.uniform(10, 20)
        elif choice == "spike_pressure":
            df.loc[i, "line_pressure_bar"] += np.random.uniform(0.6, 1.2)
        elif choice == "pH_outlier":
            df.loc[i, "line_pH"] += np.random.uniform(0.6, 1.0)

    return df, reasons

# ------------------------------
# Final quality scoring (batch)
# ------------------------------
def score_batch_quality(df_batch: pd.DataFrame) -> Tuple[float, str]:
    """
    Heuristic quality score 0..100 and defect label from process indicators.
    """
    # indicators over bake phase
    bmask = df_batch["phase"].eq("bake")
    if bmask.any():
        core = df_batch.loc[bmask, "core_temp_c"].median()
        dwell = df_batch.loc[bmask, "dwell_time_min"].median()
        z1 = df_batch.loc[bmask, "oven_z1_c"].median()
        z2 = df_batch.loc[bmask, "oven_z2_c"].median()
        z3 = df_batch.loc[bmask, "oven_z3_c"].median()
    else:
        core = dwell = z1 = z2 = z3 = 0

    moist_after = df_batch["product_moisture"].iloc[-1]
    mix_speed_mean = df_batch.loc[df_batch["phase"].eq("mix"), "mixer_speed_rpm"].mean()

    # ideal ranges (very approximate)
    score = 100.0
    # bake core temp
    if core < 88: score -= (88 - core) * 2.0
    if core > 98: score -= (core - 98) * 1.5
    # moisture
    if moist_after < df_batch["target_moisture"].iloc[0] - 0.02:
        score -= 10
    # dwell time extremes
    if dwell < 18: score -= (18 - dwell) * 1.2
    if dwell > 40: score -= (dwell - 40) * 1.0
    # mixing too low/high
    if mix_speed_mean < 0.85 * df_batch["mixer_speed_rpm"].replace(0, np.nan).mean():
        score -= 8

    # penalties for obvious oven zone imbalances
    if (z1 - z3) > 30: score -= 8
    if (z2 < z1 - 25): score -= 6

    score = float(np.clip(score, 0, 100))

    # derive defect text
    defect = "OK"
    if score < 90: defect = "minor_variation"
    if score < 80: defect = "process_deviation"
    if score < 70: defect = "under_or_over_baked"
    if score < 60: defect = "quality_alert"
    if score < 50: defect = "reject"

    return score, defect

# ------------------------------
# Main build
# ------------------------------
def build_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_rows = []
    cur_start = pd.Timestamp("2024-01-01 08:00:00")

    anomaly_batches = set(np.random.choice(
        np.arange(1, N_BATCHES+1), size=int(N_BATCHES*ANOMALY_BATCH_FRACTION), replace=False
    ))

    for b in range(1, N_BATCHES+1):
        ctx = make_batch_context(b)
        df_b = simulate_process_series(ctx, cur_start)

        if b in anomaly_batches:
            defect = random.choice(DEFECT_TYPES)
            df_b = inject_batch_level_anomaly(df_b, defect_type=defect)
            df_b["defect_type"] = defect
        else:
            df_b["defect_type"] = "none"

        df_b, row_reasons = inject_row_level_noise(df_b)
        df_b["row_anomaly_reason"] = row_reasons.fillna("")

        # batch score
        score, defect_label = score_batch_quality(df_b)
        df_b["quality_score"] = score
        df_b["final_quality"] = np.where(score >= 70, "Pass", "Fail")

        all_rows.append(df_b)

        # next batch starts after previous ends + small gap
        cur_start = df_b["timestamp"].iloc[-1] + pd.Timedelta(minutes=10)

    df = pd.concat(all_rows, ignore_index=True)

    # row-level anomaly flag if any reason set or defect_type != none and phase relevant
    df["is_anomaly"] = (
        (df["row_anomaly_reason"] != "") |
        (df["defect_type"] != "none")
    ).astype(int)

    # Create a batch summary table
    batch_summary = (
        df.groupby("batch_id")
          .agg(
              recipe_type=("recipe_type", "first"),
              shift=("shift", "first"),
              defect_type=("defect_type", lambda s: s.replace("none", np.nan).dropna().mode().iloc[0] if (~s.eq("none")).any() else "none"),
              quality_score=("quality_score", "first"),
              final_quality=("final_quality", "first"),
              ambient_temp_c=("ambient_temp_c", "first"),
              time_since_maint_hr=("time_since_maint_hr", "first"),
          )
          .reset_index()
    )

    return df, batch_summary

def main() -> None:
    os.makedirs("data", exist_ok=True)
    df, batch_summary = build_dataset()
    df.to_csv("data/fnb_timeseries.csv", index=False)
    batch_summary.to_csv("data/fnb_batches.csv", index=False)
    print("✅ Generated: data/fnb_timeseries.csv  (rows: {}, cols: {})".format(*df.shape))
    print("✅ Generated: data/fnb_batches.csv     (rows: {}, cols: {})".format(*batch_summary.shape))

if __name__ == "__main__":
    main()
