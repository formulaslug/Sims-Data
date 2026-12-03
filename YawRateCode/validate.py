"""
Validation harness: run every model on a log and score it against the gyro.

Usage:
    python validate.py path/to/log.csv      # a log in the agreed format
    python validate.py --demo               # synthetic data, no log needed

Expected columns (the agreed loader format, all SI):
    time [s], speed [m/s], steer [rad, road wheel], yaw_rate [rad/s, gyro,
    bias removed], ay [m/s^2], ax [m/s^2]

Outputs metrics per model and an overlay plot (yaw_rate_validation.png).
"""

import sys

import numpy as np
import pandas as pd

from params import CarParams
from models import kinematic, steady_state, bicycle, load_sensitive

MODELS = {
    "kinematic": kinematic,
    "steady_state": steady_state,
    "bicycle": bicycle,
    "load_sensitive": load_sensitive,
}


def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def r_squared(pred, truth):
    ss_res = np.sum((truth - pred) ** 2)
    ss_tot = np.sum((truth - np.mean(truth)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def score(df, params):
    truth = df["yaw_rate"].to_numpy()
    print(f"{'model':<16}{'RMSE [rad/s]':>14}{'R^2':>8}")
    results = {}
    for name, model in MODELS.items():
        pred = model(df, params)
        results[name] = pred
        print(f"{name:<16}{rmse(pred, truth):>14.4f}{r_squared(pred, truth):>8.3f}")
    return results


def cross_checks(df):
    """Sanity checks on the data itself (Segers ch 7)."""
    ok_speed = df["speed"] > 3.0
    if ok_speed.any():
        # r should roughly equal ay/V in steady corners
        ratio = df.loc[ok_speed, "yaw_rate"] / (df.loc[ok_speed, "ay"] / df.loc[ok_speed, "speed"]).replace(0, np.nan)
        med = np.nanmedian(ratio)
        print(f"\ncross-check r vs ay/V: median ratio = {med:.2f} "
              f"(should be near 1; near -1 means a sign flip)")
    straight = ok_speed & (df["steer"].abs() < np.deg2rad(1))
    if straight.any():
        bias = df.loc[straight, "yaw_rate"].mean()
        print(f"gyro bias on straights: {np.rad2deg(bias):+.2f} deg/s (should be ~0)")


def plot(df, results, path="yaw_rate_validation.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return
    t = df["time"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t, np.rad2deg(df["yaw_rate"]), "k-", lw=1.5, label="gyro (truth)")
    for name, pred in results.items():
        ax.plot(t, np.rad2deg(pred), lw=1, alpha=0.8, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("yaw rate [deg/s]")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nplot saved: {path}")


def make_demo(params, dt=0.01, seconds=20.0):
    """
    Synthetic 'truth' for testing without a real log: drive the bicycle
    model through a few corners, call its output the gyro (plus noise).
    """
    n = int(seconds / dt)
    t = np.arange(n) * dt
    speed = 15.0 + 5.0 * np.sin(2 * np.pi * t / 10.0)
    steer = np.deg2rad(6.0) * np.sin(2 * np.pi * t / 5.0)
    steer[t < 2.0] = 0.0
    df = pd.DataFrame({"time": t, "speed": speed, "steer": steer})
    truth = bicycle(df, params)
    rng = np.random.default_rng(0)
    df["yaw_rate"] = truth + rng.normal(0, np.deg2rad(0.8), n)
    df["ay"] = speed * truth
    df["ax"] = np.gradient(speed, dt)
    return df


if __name__ == "__main__":
    params = CarParams()
    if len(sys.argv) > 1 and sys.argv[1] != "--demo":
        df = pd.read_csv(sys.argv[1])
        missing = {"time", "speed", "steer", "yaw_rate"} - set(df.columns)
        assert not missing, f"log is missing columns: {missing}"
    else:
        print("demo mode: synthetic data (bicycle model + noise as fake gyro)")
        print("note: the fake gyro has LINEAR tires, so bicycle should win here")
        print("and load_sensitive can only tie steady_state, not beat it\n")
        df = make_demo(params)

    results = score(df, params)
    if {"ay"} <= set(df.columns):
        cross_checks(df)
    plot(df, results)
