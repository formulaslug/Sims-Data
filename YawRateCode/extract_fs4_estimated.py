"""
FS-4 runs WITHOUT a working IMU -> clean CSVs for validate.py, with yaw rate estimated
from the front wheel speeds.

    python extract_fs4_estimated.py                  # finds fs-data/FS-4 next to this code
    python extract_fs4_estimated.py /path/to/FS-4    # or point it somewhere else
    -> clean/FS-4/estimated/<folder>__<run>.csv

How the signals are made (none of them come from an IMU):
    speed    = average of the two front wheel speeds (undriven, so no wheelspin)
    yaw_rate = (front right - front left) / front track
               (in a left turn the right wheel is on the outside and turns faster)
    ay       = yaw_rate * speed      (steady-state; ignores sideslip rate)
    ax       = d(speed)/dt

Limits:
    - Needs both front wheel speeds. Sep18/19 TestTuneAndTech only logged FR, so those
      runs are skipped. The rear wheels can't stand in: they turn at the same speed in
      corners (spool / locked diff), so their difference reads ~10x too small.
    - Front wheel lockup or a wheel lifting in a corner gives a wrong yaw rate for that moment.
    - Checked on BlueMax_Oct042026: yaw follows the steering wheel (corr 0.94-0.98) and
      ay peaks at about +-1.5-2 g.

Steering scale/sign and the shared settings live in extract_fs4.py.
"""

import numpy as np
import polars as pl

from extract_fs4 import (HZ, Run, Skip, check_driving, run_all, smooth,
                         speed_from_wheels, steer_from_sensor)
from params import CarParams

P = CarParams()


def clean_estimated(run: Run) -> pl.DataFrame:
    fl, fr, _, _ = run.wheels()
    speed = speed_from_wheels(run)
    if speed is None:
        raise Skip("no wheel speeds")
    driving = check_driving(speed)
    if fl is None or fr is None:
        raise Skip(f"no {'FL' if fl is None else 'FR'} wheel speed, can't estimate yaw")

    yaw_rate = smooth((fr - fl) / P.track_front)
    steer = steer_from_sensor(run, driving, yaw_rate)
    return pl.DataFrame({"time": run.grid, "speed": speed, "steer": steer,
                         "yaw_rate": yaw_rate, "ay": yaw_rate * speed,
                         "ax": np.gradient(speed, 1 / HZ)})


if __name__ == "__main__":
    run_all(clean_estimated, "estimated")
