"""
FS-4 runs WITH a working IMU -> clean CSVs for validate.py (yaw rate measured by a gyro).

    python extract_fs4.py                  # finds fs-data/FS-4 next to this code
    python extract_fs4.py /path/to/FS-4    # or point it somewhere else
    -> clean/FS-4/measured/<folder>__<run>.csv

Uses the VDM, or the VectorNav (VCU_VN_*) if the VDM is empty. As of Dec 2026 no FS-4
driving log has either: VDM_* is empty in every file and the VectorNav only logged while
parked, so this writes nothing yet. Use extract_fs4_estimated.py for yaw rate from wheel
speeds in the meantime. Once the IMU logs on track, runs show up here with no changes.

Output columns (SI, left turn positive):
    time [s], speed [m/s], steer [rad, road wheel, NaN if no working steering sensor],
    yaw_rate [rad/s], ay [m/s^2], ax [m/s^2]

The helpers below (load_run, speed_from_wheels, steer_from_sensor, run_all) are shared
with extract_fs4_estimated.py.
"""

import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
CAR = "FS-4"

TIME_COL = "Time_ms"    # ms since logger start
HZ = 100                # output sample rate
MIN_SPEED = 3.0         # [m/s] counts as driving above this
MIN_DRIVE_S = 10.0      # skip runs with less driving than this (empty / parked / bench logs)
SKIP_FOLDERS = r"(?i)cell"   # top-level folders to ignore (regex), e.g. "P30B Cell Data"

# IMU channels: (column, scale to SI), in order of preference
# VDM: deg/s, g, mph (same as FS-3). VectorNav: GUESS rad/s, m/s^2, m/s (VN native units);
# check against extract_fs4_estimated.py the first time it logs while driving.
GYRO  = [("VDM_Z_AXIS_YAW_RATE", np.pi / 180), ("VCU_VN_BODY_WY", 1.0)]
AY    = [("VDM_Y_AXIS_ACCELERATION", 9.81),    ("VCU_VN_BODY_AR", 1.0)]
AX    = [("VDM_X_AXIS_ACCELERATION", 9.81),    ("VCU_VN_BODY_AF", 1.0)]
SPEED = [("VDM_GPS_SPEED", 0.44704),           ("VCU_VN_BODY_VX", 1.0)]
YAW_SIGN = 1            # set to -1 if the gyro reads right turns as positive
MIN_GYRO_STD = 0.05     # [rad/s] gyro counts as logging if it moves more than this while driving

# Wheel speeds (CANbus.dbc: TPERIPH_*_DATA_WHEELSPEED, rpm)
WHEEL = "TPERIPH_{}_DATA_WHEELSPEED"
TIRE_RADIUS = 0.203     # [m] Hoosier 16" unloaded; loaded is a bit smaller -> speed reads ~2% high
RPM_TO_MS = 2 * np.pi / 60 * TIRE_RADIUS
SMOOTH_S = 0.2          # [s] moving average on wheel speeds (0.1 rpm steps, noisy)

# Steering (VCU_STEERING_ANGLE, steering wheel degrees)
STEER_COL = "VCU_STEERING_ANGLE"
STEER_SIGN = -1         # raw reads right turns as positive (checked vs wheel-speed yaw, BlueMax)
# GUESS: fit from BlueMax_Oct042026 (r = V*delta/L below 0.3 g gave 2.4-2.8).
# Low for a steering rack, so the sensor scale may be off too. Replace with the measured ratio.
STEER_RATIO = 2.6
STEER_MIN_RANGE = 2.0   # [deg] sensor counts as dead if it moves less than this while driving
                        # (Comp, Jul162026 and Sep18/19 AutoX read 0.00-0.04 the whole run)


class Skip(Exception):
    """Run can't be used; the message says why."""


# Shared helpers (also used by extract_fs4_estimated.py)

def find_car_dir() -> Path:
    """Folder from argv, else walk up from this file until one has fs-data/FS-4."""
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for parent in HERE.parents:
        if (parent / "fs-data" / CAR).is_dir():
            return parent / "fs-data" / CAR
    sys.exit(f"couldn't find fs-data/{CAR}: clone fs-data next to this code, "
             f"or pass the path: python {Path(sys.argv[0]).name} /path/to/fs-data/{CAR}")


class Run:
    """One parquet log, with every channel resampled onto a shared HZ time grid."""

    def __init__(self, path: Path):
        self.raw = pl.read_parquet(path)
        if TIME_COL not in self.raw.columns or self.raw.height < 2:
            raise Skip("no data rows")
        t = self.raw[TIME_COL].cast(pl.Float64).to_numpy() / 1000
        self.t = t - t[0]
        self.grid = np.arange(0, self.t[-1], 1 / HZ)

    def channel(self, col: str):
        """Column resampled onto the grid, or None if missing / (almost) empty."""
        if col not in self.raw.columns:
            return None
        x = self.raw[col].cast(pl.Float64).to_numpy()
        ok = np.isfinite(x)
        return np.interp(self.grid, self.t[ok], x[ok]) if ok.sum() > 10 else None

    def first(self, options):
        """First (column, scale) in options that has data, scaled; else None."""
        for col, scale in options:
            x = self.channel(col)
            if x is not None:
                return x * scale
        return None

    def wheels(self):
        """(FL, FR, BL, BR) wheel speeds in m/s, each None if not logged."""
        return tuple(None if (x := self.channel(WHEEL.format(w))) is None else x * RPM_TO_MS
                     for w in ("FL", "FR", "BL", "BR"))


def smooth(x):
    n = max(1, int(SMOOTH_S * HZ))
    return np.convolve(x, np.ones(n) / n, mode="same")


def speed_from_wheels(run: Run):
    """Average of the front (undriven) wheels, else the rears; None if neither pair logged."""
    fl, fr, bl, br = run.wheels()
    if fl is not None and fr is not None:
        return smooth((fl + fr) / 2)
    if bl is not None and br is not None:
        return smooth((bl + br) / 2)
    return None


def check_driving(speed):
    driving = speed > MIN_SPEED
    if driving.sum() / HZ < MIN_DRIVE_S:
        raise Skip(f"only {driving.sum() / HZ:.0f} s of driving")
    return driving


def steer_from_sensor(run: Run, driving, yaw_rate):
    """Road-wheel steer [rad], centre offset removed on straights; all NaN if the sensor is dead."""
    sw = run.channel(STEER_COL)
    if sw is None or np.ptp(np.percentile(sw[driving], [1, 99])) < STEER_MIN_RANGE:
        return np.full_like(run.grid, np.nan)
    sw = smooth(sw)
    straight = driving & (np.abs(yaw_rate) < 0.03)
    if straight.sum() > 100:
        sw = sw - np.median(sw[straight])
    return STEER_SIGN * sw * np.pi / 180 / STEER_RATIO


def run_all(clean: Callable[[Run], pl.DataFrame], out_name: str):
    """Run clean() on every FS-4 parquet and write the results to clean/FS-4/<out_name>/."""
    car_dir = find_car_dir()
    out_dir = HERE / "clean" / CAR / out_name
    folders = sorted(d for d in car_dir.iterdir()
                     if d.is_dir() and not d.name.startswith(".") and not re.search(SKIP_FOLDERS, d.name))
    files = sorted(f for d in folders for f in d.rglob("*.parquet"))
    print(f"looking in {car_dir}")
    print(f"  folders: {[d.name for d in folders]}")
    print(f"  {len(files)} parquet files\n")
    if not files:
        sys.exit("nothing to do: no parquet files in those folders")

    n_ok = 0
    for f in files:
        # Jul162026/run3.parquet -> Jul162026__run3.csv  (spaces -> _)
        name = str(f.relative_to(car_dir).with_suffix("")).replace("/", "__").replace(" ", "_")
        try:
            df = clean(Run(f))
        except Skip as e:
            print(f"skip  {name}: {e}")
            continue
        except Exception as e:
            print(f"skip  {name}: {type(e).__name__}: {e}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_csv(out_dir / f"{name}.csv", float_precision=6)
        n_ok += 1
        drive_s = (df["speed"] > MIN_SPEED).sum() / HZ
        steer = "no steer" if df["steer"].is_nan().all() else "steer"
        print(f"ok    {name}.csv  ({df['time'][-1]:.0f} s, {drive_s:.0f} s driving, {steer})")

    print(f"\n{n_ok} / {len(files)} runs written to {out_dir}")
    return n_ok



def clean_measured(run: Run) -> pl.DataFrame:
    speed = run.first(SPEED)
    speed = np.abs(speed) if speed is not None else speed_from_wheels(run)
    if speed is None:
        raise Skip("no speed (no GPS/VectorNav speed, no wheel speeds)")
    driving = check_driving(speed)

    gyro = run.first(GYRO)
    if gyro is None or np.std(gyro[driving]) < MIN_GYRO_STD:
        raise Skip("no IMU data while driving")
    ay, ax = run.first(AY), run.first(AX)
    if ay is None or ax is None:
        raise Skip("gyro logged but accelerometer didn't")

    parked = speed < 0.3
    if parked.sum() > 100:                  # remove gyro offset
        gyro = gyro - np.median(gyro[parked])
    yaw_rate = YAW_SIGN * gyro
    steer = steer_from_sensor(run, driving, yaw_rate)
    return pl.DataFrame({"time": run.grid, "speed": speed, "steer": steer,
                         "yaw_rate": yaw_rate, "ay": YAW_SIGN * ay, "ax": ax})


if __name__ == "__main__":
    if run_all(clean_measured, "measured") == 0:
        print("no FS-4 run has IMU data while driving yet; "
              "use extract_fs4_estimated.py for yaw rate from wheel speeds")
