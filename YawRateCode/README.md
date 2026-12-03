# Yaw rate code

Formula Slug yaw rate models and the scripts that test them against real car data.

The goal was to check four yaw rate models (kinematic, steady-state, dynamic bicycle, load-sensitive) against the gyro on FS-3 and FS-4 test logs. **Most of the time went into the data, not the models.** Very few of the logs we have can be used for this. This README covers how we got there and what has to change before the next test day.

## Summary

- **The models and the scoring tool work.** On the 4 usable FS-3 runs, the load-sensitive model is best every time (mean R^2 0.67 vs about 0.4 for the others).
- **The FS-3 runs also showed** that the car understeers about 50x more than `params.py` predicts, and that steering is logged about 250 ms ahead of the gyro.
- **Most of the logs can't be used.** Only 4 of 141 FS-3 logs have steering. None of the 75 FS-4 logs has IMU data from a drive: the VDM is empty, and the VectorNav only logged while parked.
- **The extract scripts had bugs, but those were mostly the data not matching our assumptions** (missing steering channel, a time column that's always 0, null timestamps, a flipped gyro sign, a steering sensor that doesn't read zero when straight). These are fixed. See [How we got here](#how-we-got-here) and `EXTRACT_FS3_CHANGES.md`.
- **There are two FS-4 scripts on purpose.** `extract_fs4.py` is for real IMU data (none yet). `extract_fs4_estimated.py` estimates yaw rate from the front wheel speeds so FS-4 data is still usable. They're kept apart so estimated data is never mistaken for gyro data.
- **What's blocking us is the logging, not the code.** Before the models can be properly validated, the car needs a working IMU, all 4 wheel speeds and a calibrated steering sensor on track (see [What needs to happen next](#what-needs-to-happen-next)).

## Files

| File | What it does |
|---|---|
| `params.py` | Car parameters (mass, wheelbase, track, CG, tire cornering stiffness) |
| `models.py` | The four yaw rate models |
| `test_models.py` | Unit tests for the models (`python test_models.py`) |
| `validate.py` | Runs every model on one cleaned CSV and scores it against the measured yaw rate. `--demo` runs on synthetic data |
| `extract_fs3.py` | FS-3 parquet logs to cleaned CSVs |
| `extract_fs4.py` | FS-4 logs **with a working IMU** to `clean/FS-4/measured/` |
| `extract_fs4_estimated.py` | FS-4 logs **without an IMU**: yaw rate estimated from the front wheel speeds, to `clean/FS-4/estimated/` |
| `FS3_FINDINGS.md` | Full FS-3 results: calibration, model scores, timing offset, understeer |
| `EXTRACT_FS3_CHANGES.md` | What was wrong with the first FS-3 extractor and how it was fixed |
| `results/` | Figures from the FS-3 analysis |

## Quick start

```
python test_models.py                                   # model unit tests
python validate.py --demo                               # synthetic data, no logs needed

python extract_fs3.py /path/to/fs-data/FS-3             # -> clean/*.csv
python extract_fs4.py /path/to/fs-data/FS-4             # -> clean/FS-4/measured/*.csv
python extract_fs4_estimated.py /path/to/fs-data/FS-4   # -> clean/FS-4/estimated/*.csv

python validate.py clean/<run>.csv                      # score the models on one run
```

The extract scripts find `fs-data/` by themselves if it's cloned next to this repo. Otherwise pass the path.

Every cleaned CSV has the same columns, all SI with left turns positive: `time` [s], `speed` [m/s], `steer` [rad, road wheel], `yaw_rate` [rad/s], `ay` [m/s^2], `ax` [m/s^2].

## Who did what

- **Sal:** the models, car parameters and validation harness (`params.py`, `models.py`, `validate.py`, `test_models.py`), the FS-3 calibration and analysis, and the FS-4 investigation.
- **Keith:** the extraction scripts (`extract_fs3.py`, the first `extract_fs4.py`): reading the parquet logs, resampling every channel to 100 Hz, and skipping empty logs.

## How we got here

### 1. Models first, tested on fake data

Sal wrote the four models and `validate.py`, and tested them on synthetic data. Everything behaved as expected. Next step was real data.

### 2. FS-3: the extractor ran, but nothing could be scored

Keith wrote `extract_fs3.py` to turn the 141 FS-3 parquet logs into CSVs. It ran without crashing, but every model scored NaN. Working through why turned up several problems in the logs themselves:

- **No steering channel in 137 of 141 logs.** Steering (`TMAIN_DATA_STEERING`) was only logged on 03162026. Without steering, the models have nothing to predict from.
- **Broken time columns.** The Aug 2025 logs have no usable timestamp (`VDM_UTC_TIME_*` is always 0), and some Jan 2026 logs have null timestamps.
- **Sensors not calibrated.** The gyro reads about 2 deg/s while parked, it reads right turns as positive (the models use left-positive), and the steering zero is off by about 10 deg.

After fixing those, **4 of 141 FS-3 logs were usable**: the four 03162026 runs. Results on those (details in `FS3_FINDINGS.md`):

- **load_sensitive wins every run** (mean R^2 0.67 vs 0.36 to 0.41 for the others). Its lead comes from corners above 0.5 g.
- **Steering is logged about 250 ms ahead of the gyro.** That's a logging timing problem between two boards, not the car. Shifting steering by 250 ms adds 0.12 to 0.19 R^2 to every model.
- **The car understeers about 50 times more than `params.py` predicts.** The rig tire stiffnesses are probably too high for the car.
- **Speed and lateral g disagree by 10 to 45%** between GPS, wheel speeds and the accelerometer.

Four runs from one day is a small sample, so the plan was to add FS-4.

### 3. FS-4: no IMU data from any drive

Keith copied the FS-3 approach into `extract_fs4.py`. It printed "skip" for all 75 FS-4 logs. Parsing the files by hand didn't help either. We checked every file:

- **The VDM (the FS-3 IMU) is empty in all 75 FS-4 logs.** The columns (yaw rate, GPS speed, accelerations) exist, but every value is null. This is why the first `extract_fs4.py` failed on every file: it found the column names, then had no data to interpolate.
- **FS-4 has a second IMU (a VectorNav, the `VCU_VN_*` channels), but it only logged while parked.** It has data in 7 logs from Sep 19, all labelled "nothing". In those, speed is about 0, the GPS never got a fix, and yaw rate is just noise around 0. **No FS-4 drive (autocross, skidpad, BlueMax, Comp) has a single IMU sample.**
- **Steering is unreliable.** `VCU_STEERING_ANGLE` is missing on Jun 10. On Comp, Jul 16 and the Sep 18/19 autocross runs it reads 0.00 to 0.04 the whole time, so it's dead. It only works properly on BlueMax (Oct 4).
- **The front-left wheel speed wasn't logged on Sep 18/19,** which rules out the fallback below for those days.

So the logs simply don't contain the measured yaw rate we need. No parsing could have found it.

### 4. Estimating yaw rate from the wheel speeds

The only signal left that carries yaw is wheel speed. In a corner the outside wheels travel further than the inside wheels, so:

```
yaw rate = (right wheel speed - left wheel speed) / track width
```

- **The rear wheels don't work.** They turn at the same speed through corners (spool or locked diff). On a skidpad run they gave about 0.08 rad/s, against the roughly 0.9 rad/s the car must have had.
- **The front wheels do work.** They aren't driven, so they don't spin up or lock together. On the 4 BlueMax runs, the front-wheel yaw rate follows the steering wheel with a correlation of 0.94 to 0.98, and cornering comes out at about ±1.5 to 2 g, which is believable.

This gives **9 usable FS-4 runs**: 4 BlueMax runs with steering, and 5 runs (Comp, Jul 16, Jun 10) with yaw rate and speed but no steering.

### Conclusion

**The data we had wasn't enough to properly validate the models.** Of 216 logs across both cars:

- **4** (FS-3, 03162026) have a real gyro and steering. These are the only runs that test the models properly.
- **4** (FS-4, BlueMax) have steering plus a yaw rate estimated from the wheels. Usable, but the estimate isn't a gyro (see the caveats below).
- **The rest** are missing steering, a working IMU, timestamps or a wheel speed, or the car never moved.

Our code isn't the limiting factor any more; the logging is.

## Why there are two FS-4 scripts

Measured and estimated yaw rate are different kinds of data and shouldn't be mixed up:

- **`extract_fs4.py` (measured)** only writes runs where a real IMU logged while driving. That's the data the models should be judged on. Right now it writes nothing and says so. **Once the IMU is fixed, new runs appear in `clean/FS-4/measured/` with no code changes.**
- **`extract_fs4_estimated.py` (estimated)** writes runs where yaw rate is worked out from the front wheels, and `ay` and `ax` are worked out from that and from speed. It's what we can do with the current logs.

Keeping them as separate scripts with separate output folders means:
- nobody accidentally scores the models against estimated data and thinks it's a gyro result,
- each script can be run on its own, depending on what the logs contain,
- the estimate is still there later to sanity-check the IMU once it works.

The shared settings and helpers (tire radius, steering sign and ratio, file loop) are in `extract_fs4.py`, and `extract_fs4_estimated.py` imports them, so each setting only has to be changed in one place.

### Caveats on the estimated data

- **Scores on estimated runs are partly circular.** The FS-4 steering ratio (2.6) was fitted against the wheel-speed yaw rate on the same BlueMax runs. That makes the models look better than they are (R^2 about 0.97). Don't quote those scores until the real steering ratio is measured.
- **`validate.py`'s `r vs ay/V` check means nothing on estimated runs,** because `ay` is calculated from `r` there.
- **The two front wheels read about 2 deg/s apart when driving straight,** probably from slightly different tire sizes. `validate.py` reports this as "gyro bias".
- **A locked or lifted front wheel gives a wrong yaw rate** at that moment.

## What needs to happen next

For electrical/DAQ, before the next test day:

1. **Get the IMU logging while driving.** Find out why the VDM is empty and why the VectorNav only logs while parked (wiring, logger config or CAN IDs), and why its GPS never gets a fix.
2. **Fix the front-left wheel speed sensor.** It dropped out on Sep 18/19.
3. **Calibrate `VCU_STEERING_ANGLE`.** Find out why it reads about 0 on most days, and measure the real steering ratio (wheel angle vs road wheel angle).
4. **Check timing between boards.** On FS-3, steering was logged 250 ms ahead of the gyro.

For us, once there's good data:

- **Run a constant-radius skidpad** with the IMU working. At a known radius, yaw rate = V / R and lateral accel = V² / R, so one test calibrates speed, gyro and accelerometer against each other and gives the understeer gradient directly.
- **Fit the front and rear cornering stiffness (or the understeer gradient) to the data** instead of using rig values (see `FS3_FINDINGS.md`).
- **Re-run `validate.py` on `clean/FS-4/measured/`** and compare with the FS-3 results.
