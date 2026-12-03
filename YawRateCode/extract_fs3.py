"""
Turn every FS-3 parquet run into a clean CSV for validate.py.

    python extract_fs3.py                 # finds fs-data/FS-3 cloned next to this repo, writes ./clean/
    python extract_fs3.py /path/to/FS-3   # or point it somewhere else

Output columns (SI, left turn positive):
    time [s], speed [m/s], steer [rad, road wheel], yaw_rate [rad/s, bias removed],
    ay [m/s^2], ax [m/s^2]

Only runs with a steering channel, a real time column and some actual driving are
written (as of now that's the four 03162026 runs). Everything else is skipped,
since validate.py can't score a run without steer.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent


def find_fs3() -> Path:
    """Walk up from this file until a folder has fs-data/FS-3 in it,
    e.g. a parent folder holding both this repo and fs-data/."""
    for parent in HERE.parents:
        if (parent / "fs-data" / "FS-3").is_dir():
            return parent / "fs-data" / "FS-3"
    sys.exit("couldn't find fs-data/FS-3: clone fs-data next to this repo, "
             "or pass the path: python extract_fs3.py /path/to/fs-data/FS-3")


FS3_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else find_fs3()
OUT_DIR = HERE / "clean"

# raw column -> (output name, multiply by)   [deg/s->rad/s, mph->m/s, g->m/s^2]
CHANNELS = {
    "VDM_Z_AXIS_YAW_RATE":     ("yaw_rate", np.pi / 180),
    "VDM_GPS_SPEED":           ("speed",    0.44704),
    "VDM_Y_AXIS_ACCELERATION": ("ay",       9.81),
    "VDM_X_AXIS_ACCELERATION": ("ax",       9.81),
}
# steering wheel angle in degrees (CANbus.dbc: TMAIN_DATA_STEER, 0.1 deg/bit),
# only logged on 03162026. Positive = left turn (checked against the gyro).
STEER_COL = "TMAIN_DATA_STEERING"
# GUESS: fit from the 03162026 runs at 3-8 m/s, where the kinematic model
# holds (runs gave 3.9-4.9). Replace with the measured ratio from the car.
STEER_RATIO = 4.3
STEER_SCALE = np.pi / 180 / STEER_RATIO   # wheel deg -> road wheel rad
# the IMU reads right turns as positive (gyro checked against GPS heading on
# 03162026), so flip yaw_rate and ay to left-positive
YAW_SIGN = -1
# known time columns -> seconds per unit. VDM_UTC_TIME_* are not usable
# (always 0 in the 08102025/08172025 logs), so those runs get skipped.
TIME_COLS = {"Time_ms": 1e-3, "timestamp": 1.0}
HZ = 100                # output sample rate
MIN_SPEED = 3.0         # [m/s] counts as driving above this
MIN_DRIVE_S = 10.0      # skip runs with less driving than this (empty / parked / bench logs)


def clean(path: Path) -> pl.DataFrame:
    names = pl.scan_parquet(path).collect_schema().names()
    tcol = next((c for c in TIME_COLS if c in names), None)
    if tcol is None:
        raise ValueError("no usable time column")
    if STEER_COL not in names:
        raise ValueError(f"no steering channel ({STEER_COL})")
    cols = [tcol, *CHANNELS, STEER_COL]
    # some logs have a null timestamp, and polars sorts nulls first
    raw = (pl.read_parquet(path, columns=cols)
           .filter(pl.col(tcol).is_not_null() & pl.col(tcol).is_not_nan())
           .sort(tcol))
    if raw.height < 2:
        raise ValueError("file has no data rows")

    t = raw[tcol].cast(pl.Float64).to_numpy()
    t = (t - t[0]) * TIME_COLS[tcol]
    if t[-1] < 1.0:
        raise ValueError("run shorter than 1 s")

    # put every channel on one evenly spaced time grid (channels log at different rates)
    grid = np.arange(0, t[-1], 1 / HZ)
    def resample(col):
        x = raw[col].cast(pl.Float64).to_numpy()
        ok = np.isfinite(x)
        if ok.sum() < 2:
            raise ValueError(f"{col} is empty")
        return np.interp(grid, t[ok], x[ok])

    out = {"time": grid}
    for col, (name, scale) in CHANNELS.items():
        out[name] = resample(col) * scale
    out["speed"] = np.abs(out["speed"])

    # gyro offset: median reading while parked; if never parked, median on straights
    # (not the whole run, which would subtract real turning on a lopsided track)
    r = out["yaw_rate"]
    parked = out["speed"] < 0.3
    straight = (out["speed"] > 5) & (np.abs(out["ay"]) < 0.1 * 9.81)
    if parked.sum() > 100:
        r = r - np.median(r[parked])
    elif straight.sum() > 100:
        r = r - np.median(r[straight])
    out["yaw_rate"] = YAW_SIGN * r
    # ay comes from the same IMU frame (right positive), so it flips too
    out["ay"] = YAW_SIGN * out["ay"]

    # steering sensor zero drifts (about +10 deg on 03162026): take the median
    # wheel angle while driving straight (moving, gyro under 2 deg/s) as zero
    sw = resample(STEER_COL)
    straight = (out["speed"] > 5) & (np.abs(out["yaw_rate"]) < np.deg2rad(2))
    if straight.sum() < 100:
        raise ValueError("not enough straight driving to zero the steering")
    out["steer"] = (sw - np.median(sw[straight])) * STEER_SCALE

    return pl.DataFrame(out).select("time", "speed", "steer", "yaw_rate", "ay", "ax")


if __name__ == "__main__":
    # only the test-day folders (named MMDDYYYY), not PreparedData/testingZone/etc.
    days = [d for d in FS3_DIR.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8]
    files = sorted(f for d in days for f in d.rglob("*.parquet"))
    print(f"looking in {FS3_DIR}  (exists: {FS3_DIR.exists()})  ->  {len(files)} parquet files")
    if not files:
        sys.exit("nothing to do: wrong folder? pass the path, e.g. python extract_fs3.py /path/to/fs-data/FS-3")
    OUT_DIR.mkdir(exist_ok=True)
    for f in files:
        name = str(f.relative_to(FS3_DIR).with_suffix("")).replace("/", "__")
        try:
            df = clean(f)
            driving = (df["speed"] > MIN_SPEED).sum() / HZ  # seconds spent driving
            if driving < MIN_DRIVE_S:
                print(f"skip  {name}: only {driving:.0f} s of driving")
                continue
            df.write_csv(OUT_DIR / f"{name}.csv", float_precision=6)
            print(f"ok    {name}.csv  ({df['time'][-1]:.0f} s)")
        except Exception as e:
            print(f"skip  {name}: {type(e).__name__}: {e}")
