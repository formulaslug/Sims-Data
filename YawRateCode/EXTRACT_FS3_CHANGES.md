# Changes to extract_fs3.py

`extract_fs3.py` ran without crashing, but `validate.py` couldn't use what it made: every model came out as NaN. This file lists what was wrong, what I changed and what still needs checking.

## How to run it

```
python extract_fs3.py /path/to/fs-data/FS-3
python validate.py clean/03162026__daniel_warmup.csv
```

Pass the path unless `fs-data/` sits next to the repo.

## What was wrong

I ran it on all 141 FS-3 parquet files before making any changes.

| Days | Files | What happened |
|---|---|---|
| 11222025, 11082025, 03162026, 10082025, 10112025, one file from 01112026 | 37 | CSV written, but `steer` was all NaN |
| 01112026, 01172026 | 38 | Crashed: `arange: cannot compute length` |
| 08102025, 08172025 | 64 | Wrote an empty CSV (headers only), then printed "skip" |
| `wheels...`, `no_whe...` | 2 | Crashed in interp |

1. **No steering.** `STEER_COL = None`, so `steer` was always NaN and every model scored `RMSE nan, R^2 nan`.
2. **Wrong time column.** "First column with 'time' in its name" picks `VDM_UTC_TIME_HOURS` in the Aug 2025 logs. That column is always 0, so the output was empty.
3. **Null timestamp.** Some Jan 2026 logs have one null in `Time_ms`. Polars sorts nulls first, so `t[0]` was NaN and the run crashed.
4. **Empty CSVs.** In the Aug logs the error comes after `write_csv`, so empty files ended up in `clean/`.
5. **Yaw sign.** The IMU reads right turns as positive, so `YAW_SIGN = 1` was wrong.

## What I changed

**Steering**
- `STEER_COL = "TMAIN_DATA_STEERING"`. It's the only steering channel in FS-3. `CANbus.dbc` says it's steering wheel degrees, at 0.1 deg per bit.
- The steering sensor's zero is off by about +10 deg. The script now removes it separately for each run, using the median wheel angle while driving straight (speed over 5 m/s, gyro under 2 deg/s).
- `STEER_RATIO = 4.3` (see "Still open" below).
- `STEER_SCALE = pi/180 / STEER_RATIO` converts wheel degrees to road wheel radians.

**Sign**
- `YAW_SIGN = -1`. I compared the gyro to the rate of change of GPS heading (`VDM_GPS_TRUE_COURSE`). Heading rate is positive for right turns, and the gyro had the same sign as it. So the IMU follows the SAE convention (right turn positive).
- `ay` is flipped too, because it comes from the same IMU. If you flip only the gyro, the `r vs ay/V` check in `validate.py` goes negative.
- The steering channel was already left-positive, so it isn't flipped.

**Time**
- `TIME_COL` is replaced by `TIME_COLS = {"Time_ms": 1e-3, "timestamp": 1.0}`: the known time columns and how many seconds one unit is. The old step-size unit guess is gone.
- Rows with a null or NaN time are dropped before sorting.

**Skipping**
- A run is skipped, with the reason printed and no CSV written, if it has:
  - no usable time column,
  - no steering channel,
  - a channel that is all empty,
  - less than 1 s of data,
  - or too little straight driving to zero the steering.

**Other**
- Fixed the `clean_fs3.py` name in the docstring and error messages. The file is called `extract_fs3.py`.
- Added `clean/` to `.gitignore`.

## Results now

Out of 141 files, 4 come out: the four 03162026 runs, the only ones with steering. The other 137 are skipped: 73 have no steering and 64 have no usable time column.

R^2 from `validate.py`:

| Run | kinematic | steady_state | bicycle | load_sensitive |
|---|---|---|---|---|
| 2_steeper_regen_curve | 0.40 | 0.42 | 0.45 | 0.63 |
| 4 | 0.09 | 0.12 | 0.17 | 0.67 |
| 5 | 0.38 | 0.40 | 0.42 | 0.69 |
| daniel_warmup | 0.63 | 0.63 | 0.65 | 0.71 |

`load_sensitive` scores best on every run. On the plot, all the models follow the gyro through every corner and overshoot the sharpest peaks. That overshoot is what pulls run 4 down for the other three models.

## Still open

- **Steering ratio is a guess.** I fit 4.3 from these same runs at 3 to 8 m/s, where the kinematic model should hold. The four runs gave 3.9 to 4.9. Because the fit uses the data the models are scored on, the kinematic score is a bit too good. Put in the measured ratio from the car if anyone has it.
- **r vs ay/V is about 0.75, not 1.** That's a steady ~25% scale mismatch. The first thing to check is whether `VDM_GPS_SPEED` really is mph (the script assumes mph).
- **Gyro bias on straights is still 1.5 to 2.9 deg/s** according to `validate.py`. The gyro offset (median while parked) or the steering zero could be tightened.
- **Only 4 usable runs in FS-3.** No other FS-3 run logged steering. The FS-4 data might have more.
