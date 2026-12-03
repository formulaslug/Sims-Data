# Yaw rate models vs FS-3 data: findings

This compares the four yaw rate models in `models.py` with the gyro on real FS-3 runs, using the cleaned data from `extract_fs3.py` (see [EXTRACT_FS3_CHANGES.md](EXTRACT_FS3_CHANGES.md) for what was changed to make that work).

## Summary

- **load_sensitive is the best model on every run.** Its mean R^2 while moving is 0.67, against 0.36 to 0.41 for the other three. Its lead comes entirely from corners above 0.5 g.
- **Steering is logged about 250 ms ahead of the gyro.** The bicycle model expects about 0 to 10 ms of physical delay, so most of this looks like a timing offset between the TMAIN board (steering) and the VDM board (IMU). Correcting for it adds about 0.12 to 0.19 R^2 to every model.
- **The car understeers far more than `params.py` predicts.** The data gives an understeer gradient of about 0.003 rad/(m/s^2) (about 1.7 deg/g). The model's is 6.2e-5 (0.035 deg/g), about 50 times smaller. The rig cornering stiffnesses are probably too high, especially at the front.
- **Speed and lateral g don't agree.** GPS speed, wheel speed and ay/V disagree by 10 to 45%. This changes the fitted steering ratio but not which model wins.
- Only 4 of 141 FS-3 logs can be used for this (the 03162026 runs). They're the only ones with steering logged.

## What was run

| Step | Command | Result |
|---|---|---|
| Model unit tests | `python test_models.py` | 13/13 passed |
| Synthetic demo | `python validate.py --demo` | bicycle wins (R^2 1.000), r vs ay/V = 1.00, bias -0.05 deg/s, as expected |
| Extract FS-3 | `python extract_fs3.py <FS-3 path>` | 4 CSVs written. 137 skipped: 73 have no steering, 64 have no usable time column |
| Validate real runs | `python validate.py clean/<run>.csv` | Scores below |
| Deeper analysis | one-off scripts (calibration, timing, sensitivity, figures) | Numbers and figures below |

## The data

All four usable runs are from 03162026. In the cleaned data:

| Run | Length [s] | Moving (>3 m/s) [s] | Top speed [m/s] | Max yaw rate [deg/s] | Max lateral accel [g] |
|---|---|---|---|---|---|
| 2_steeper_regen_curve | 414 | 240 | 28.8 | 89 | 2.10 |
| 4 | 529 | 192 | 29.3 | 77 | 1.79 |
| 5 | 478 | 363 | 24.4 | 83 | 1.79 |
| daniel_warmup | 486 | 233 | 28.1 | 77 | 2.16 |

Raw sample rates:
- Gyro and accelerometers: about 100 Hz.
- Steering: 20 Hz.
- GPS speed and heading: 10 Hz.
- New GPS position fixes: only 2 to 4 Hz.

`extract_fs3.py` resamples everything onto a 100 Hz grid by linear interpolation.

## Calibration: how each correction was worked out

### Gyro offset

While parked (speed < 0.3 m/s), the gyro reads 1.8 to 2.7 deg/s instead of 0. The median of that reading is subtracted from each run.

| Run | Parked time [s] | Gyro offset [deg/s] |
|---|---|---|
| 2_steeper_regen_curve | 164 | +1.91 |
| 4 | 319 | +1.92 |
| 5 | 111 | +1.83 |
| daniel_warmup | 240 | +2.72 |

### Sign convention

The models use left turn = positive yaw (ISO). To check the IMU's sign, I compared the gyro with the rate of change of GPS heading. Compass heading increases clockwise, so its rate is positive in a right turn.

| Run | corr(heading rate, gyro) | corr(heading rate, steering) |
|---|---|---|
| 2_steeper_regen_curve | +0.32 | -0.25 |
| 4 | +0.39 | -0.30 |
| 5 | +0.46 | -0.34 |
| daniel_warmup | +0.54 | -0.45 |

- The gyro has the same sign as heading rate in every run, so it reads right turns as positive. `yaw_rate` and `ay` (which comes from the same IMU) are flipped.
- Steering has the opposite sign, so it already reads left turns as positive.
- The correlations are weak because GPS heading only updates a few times a second, but all 8 have the expected sign.

### Steering offset and ratio

`TMAIN_DATA_STEERING` is steering wheel angle in degrees (`CANbus.dbc`).

- **Offset:** its median while driving straight (speed > 5 m/s, gyro < 2 deg/s) is 9.3 to 10.9 deg instead of 0. That median is subtracted.
- **Ratio:** at low speed the kinematic model should hold:

  ```
  r = V * (steering wheel angle / ratio) / L
  ```

  A least-squares fit of the ratio over all samples at 3 to 8 m/s with more than 5 deg of wheel angle gives:

| Run | Steering offset [deg] | Fitted ratio (3-8 m/s) | Seconds used |
|---|---|---|---|
| 2_steeper_regen_curve | +10.5 | 3.92 | 29 |
| 4 | +10.9 | 4.24 | 31 |
| 5 | +9.9 | 4.32 | 40 |
| daniel_warmup | +9.3 | 4.88 | 42 |

`STEER_RATIO = 4.3` is used for now. It's a placeholder until someone measures the real ratio on the car.

Once corrected, steering tracks yaw well. The correlation between corrected steering and `yaw_rate * L / V` while moving is 0.84 to 0.89.

## Results

### Model scores (moving only, speed > 3 m/s)

RMSE [rad/s] / R^2:

| Run | kinematic | steady_state | bicycle | load_sensitive |
|---|---|---|---|---|
| 2_steeper_regen_curve | 0.401 / 0.39 | 0.396 / 0.41 | 0.385 / 0.44 | **0.316 / 0.62** |
| 4 | 0.501 / 0.06 | 0.492 / 0.10 | 0.480 / 0.14 | **0.301 / 0.66** |
| 5 | 0.421 / 0.38 | 0.415 / 0.40 | 0.407 / 0.42 | **0.297 / 0.69** |
| daniel_warmup | 0.300 / 0.62 | 0.298 / 0.63 | 0.291 / 0.65 | **0.264 / 0.71** |
| **Mean R^2** | 0.36 | 0.38 | 0.41 | **0.67** |

`validate.py` scores the whole log, including time parked, which gives slightly different numbers. The ranking is the same.

The ranking is the same in every run: load_sensitive > bicycle > steady_state > kinematic.

- The gap between kinematic, steady_state and bicycle is small, because with `params.py`'s near-neutral K, steady_state is almost the same as kinematic.
- Bicycle gains only about 0.03 from yaw dynamics. The 250 ms timing error is much bigger than the dynamics it models.

![Zoomed overlay of models vs gyro](results/overlay_zoom.png)

In this window the four models almost sit on top of each other. They turn into corners before the gyro does (the timing offset) and overshoot the big peaks (not enough understeer).

### Error grows with cornering load

RMSE [deg/s], averaged over the four runs, split by measured lateral acceleration:

| Lateral accel | Time [s] | kinematic | steady_state | bicycle | load_sensitive |
|---|---|---|---|---|---|
| < 0.5 g | 482 | 11.0 | 10.9 | 10.3 | 10.3 |
| 0.5 to 1 g | 270 | 23.9 | 23.6 | 22.7 | **18.1** |
| > 1 g | 276 | 35.1 | 34.5 | 34.1 | **23.5** |

![RMSE by lateral g band](results/rmse_by_g.png)

Below 0.5 g all four models are about equal. Above 1 g, load_sensitive's error is a third lower. That's where its tire softening adds understeer the other models are missing.

### Peak overshoot

Model / gyro ratio, median over samples where the gyro reads more than 40 deg/s:

| Run | kinematic | steady_state | bicycle | load_sensitive |
|---|---|---|---|---|
| 2_steeper_regen_curve | 1.12 | 1.11 | 1.12 | 1.08 |
| 4 | 1.18 | 1.17 | 1.18 | 1.14 |
| 5 | 1.28 | 1.28 | 1.28 | 1.21 |
| daniel_warmup | 1.05 | 1.05 | 1.06 | 1.04 |

Every model predicts 4 to 28% too much yaw in hard corners.

## Finding 1: steering is logged about 250 ms ahead of the gyro

I cross-correlated corrected steering with measured yaw rate (speed > 4 m/s) and found the shift that lines them up best. I did the same with the bicycle model's predicted yaw rate, to see how much delay the physics alone produces.

| Run | Measured delay [ms] | Bicycle model delay [ms] | Unexplained [ms] |
|---|---|---|---|
| 2_steeper_regen_curve | 270 | 10 | 260 |
| 4 | 260 | 0 | 260 |
| 5 | 230 | 0 | 230 |
| daniel_warmup | 250 | 0 | 250 |

![Steering to yaw cross-correlation](results/steer_yaw_lag.png)

Why this looks like a logging problem and not the car:
- `ay` lines up with the gyro to within 10 to 20 ms (same VDM board), and steering leads `ay` by 200 to 240 ms too. So the two VDM signals agree with each other, and the steering is the odd one out.
- With the inertia and tire values in `params.py`, the bicycle model settles within a few tens of ms, nowhere near 250 ms.

Correcting it is the biggest single improvement available (see the sensitivity table below). Suggested fix: add a `STEER_DELAY_S = 0.25` in `extract_fs3.py` that shifts steering later. Better still, find out why the TMAIN and VDM timestamps disagree.

## Finding 2: the car understeers much more than `params.py` says

The steady-state model is:

```
r = V * delta / (L + K * V^2)
K = (m / L) * (b / Cf - a / Cr)
```

With `params.py` values:
- m / L = 300 / 1.590 = 188.7 kg/m
- b / Cf = 0.7365 / 48078 = 1.532e-5
- a / Cr = 0.8535 / 56934 = 1.499e-5

So K = 188.7 * (1.532e-5 - 1.499e-5) = **6.2e-5 rad/(m/s^2), about 0.035 deg/g**. That's almost neutral steer.

To get K from the data, rearrange the formula for each sample:

```
K = (V * delta / r - L) / V^2
```

and take the median over samples with V > 8 m/s, |delta| > 1 deg and |r| > 0.2 rad/s:

| Run | K fitted [rad/(m/s^2)] | [deg/g] |
|---|---|---|
| 2_steeper_regen_curve | 0.0042 | 2.4 |
| 4 | 0.0038 | 2.1 |
| 5 | 0.0031 | 1.7 |
| daniel_warmup | 0.0006 | 0.3 |
| Mean | 0.0029 | 1.7 |

That's about 50 times the model's value. Another sign of the same thing: if the steering ratio is fitted to the whole run instead of just low speed, the models want 6 to 8. That's the fit adding understeer the only way it can.

What that means for the tires, as an example: keep Cr = 56.9 kN/rad and solve for Cf to give K = 0.003:

```
b / Cf = 0.003 / 188.7 + a / Cr = 1.59e-5 + 1.50e-5 = 3.09e-5
Cf = 0.7365 / 3.09e-5 = 23.8 kN/rad
```

That's about half the rig value (48.1 kN/rad). Rig stiffnesses are usually higher than what the car sees. Steering compliance, compliance steer and load transfer all lower the effective front stiffness. This fitted K bundles all of those together, plus the uncertainty in steering ratio and speed scale below. Treat it as an effective value, not a tire property.

This is also why load_sensitive wins: its load-transfer softening is the only part of any model that adds real understeer.

## Finding 3: speed and lateral g don't agree

If speed, yaw rate and lateral g are all correct, a car in a steady corner gives `r = ay / V`. Three checks:

| Check | 2_steeper | 4 | 5 | daniel | Means |
|---|---|---|---|---|---|
| r / (ay/V), median | 0.75 | 0.76 | 0.79 | 0.73 | V too low or ay too high by about 1.3x |
| Speed from GPS position / `VDM_GPS_SPEED` | 1.11 | 1.13 | 1.10 | 1.11 | GPS speed may read about 10% low |
| Wheel speed / GPS speed (0.2032 m radius) | 1.38-1.49 | 1.19-1.49 | 1.23-1.45 | 1.43-1.50 | wheels read about 45% higher |

- `CANbus.dbc` confirms `VDM_GPS_SPEED` is in mph (0.01 mph per bit), so the mph conversion is right.
- Speed from GPS position is only a rough check, because fixes come in at 2 to 4 Hz.
- GPS speed also lags wheel speed by about 0.65 to 0.7 s in three of the runs.

The most consistent explanation is that `ay` reads about 25% high. That would bring the 2.1 g peaks down to about 1.6 g, which is more believable for this car. Wheel speed scaling (sensor teeth or radius) also looks off. This doesn't change the model scores directly: load_sensitive works out ay from V and r itself, and the other models don't use ay. It does affect the g bands above and the cross-check in `validate.py`.

### Sensitivity: does any of this change the conclusions?

I re-ran all four models with speed scaled by 1.0, 1.11 or 1.33 and with steering shifted or not shifted. In each case I refit the steering ratio at 3 to 8 m/s. Values are mean R^2 while moving, over the four runs:

| Speed scale | Steering shifted? | Fitted ratio | K fit | kinematic | steady_state | bicycle | load_sensitive |
|---|---|---|---|---|---|---|---|
| 1.00 | no | 4.34 | 0.0029 | 0.34 | 0.36 | 0.39 | 0.67 |
| 1.00 | yes | 4.16 | 0.0030 | 0.52 | 0.54 | 0.55 | 0.79 |
| 1.11 | no | 4.76 | 0.0024 | 0.31 | 0.34 | 0.37 | 0.70 |
| 1.11 | yes | 4.47 | 0.0027 | 0.45 | 0.48 | 0.50 | 0.81 |
| 1.33 | no | 5.53 | 0.0018 | 0.22 | 0.26 | 0.31 | 0.76 |
| 1.33 | yes | 5.27 | 0.0019 | 0.40 | 0.44 | 0.46 | **0.87** |

Each row refits the ratio for each run, so the first row differs slightly from the fixed-4.3 results above.

- **Shifting steering helps every model in every case**, by +0.11 to +0.19 R^2.
- **The ranking never changes.**
- **The speed scale mostly moves the fitted ratio** (4.2 to 5.5). It also shrinks the understeer gap a little, but K stays 30 to 50 times the model value.

## Leftover gyro bias on straights

`validate.py` reports +1.5 to +2.9 deg/s on "straights" even after the parked offset is removed (medians +0.9 to +1.8). It defines straights as |steer| < 1 deg. With steering 250 ms early, that also catches corner entries and exits where the car is still yawing. This should shrink once the timing is fixed. If it doesn't, the gyro offset may drift between parked and driving.

## Recommendations

In order of payoff:

1. **Fix the steering timing.** Shift steering 250 ms later in `extract_fs3.py` now, and ask whoever owns TMAIN/VDM logging why their timestamps disagree.
2. **Run a constant-radius skidpad test.** At a known radius R:
   - yaw rate = V / R
   - lateral accel = V^2 / R

   One test calibrates speed, the gyro and the accelerometer against each other, and steering angle vs lateral g gives K directly.
3. **Measure the steering ratio on the car.** Turn the wheel to known angles and measure the road wheel angle. Then `STEER_RATIO` stops being a fitted guess.
4. **Fit Cf and Cr (or K) to the data** instead of using rig values. A starting point is Cf of about 24 kN/rad, or K of about 0.003 rad/(m/s^2).
5. **Check FS-4 logs for steering.** Four runs from one day is a small sample.

## Reproducing

- The model tests, demo, extraction and per-run validation use the commands in the "What was run" table.
- The calibration, timing, sensitivity and figure numbers came from one-off scripts that aren't in the repo yet.
- Figures are in `results/`.
