"""
Sanity tests for the yaw rate models, using made-up inputs.
Run with:  python test_models.py
"""

import dataclasses

import numpy as np
import pandas as pd

from params import CarParams
from models import kinematic, steady_state, bicycle, load_sensitive

params = CarParams()


def make_df(speed, steer_deg, duration=None, dt=0.01):
    """Build a fake log in the agreed format."""
    if duration is not None:
        n = int(duration / dt)
        return pd.DataFrame({
            "time": np.arange(n) * dt,
            "speed": np.full(n, float(speed)),
            "steer": np.full(n, np.deg2rad(float(steer_deg))),
        })
    speed = np.atleast_1d(speed).astype(float)
    steer = np.deg2rad(np.atleast_1d(steer_deg).astype(float))
    return pd.DataFrame({
        "time": np.arange(len(speed)) * dt,
        "speed": speed,
        "steer": steer,
    })


def test_kinematic_hand_calc():
    # 10 m/s, 5 deg, L = 1.59 m  ->  0.549 rad/s (worked by hand)
    r = kinematic(make_df(10, 5), params)
    assert np.isclose(r[0], 0.549, atol=1e-3), r


def test_kinematic_no_steer_no_yaw():
    assert kinematic(make_df(20, 0), params)[0] == 0


def test_kinematic_sign_follows_steer():
    r = kinematic(make_df([10, 10], [5, -5]), params)
    assert r[0] > 0 and r[1] < 0


def test_kinematic_doubles_with_speed():
    r = kinematic(make_df([10, 20], [5, 5]), params)
    assert np.isclose(r[1], 2 * r[0])


def test_steady_state_neutral_equals_kinematic():
    # neutral steer: b/Cf == a/Cr  ->  K = 0  ->  same as kinematic
    neutral = dataclasses.replace(params, C_front=50000.0,
                                  C_rear=50000.0 * params.a / params.b)
    assert abs(neutral.K_understeer) < 1e-9
    df = make_df([5, 15, 25], [4, 4, 4])
    assert np.allclose(steady_state(df, neutral), kinematic(df, neutral))


def test_steady_state_understeer_below_kinematic():
    # understeering car turns less than geometry predicts, worse with speed
    under = dataclasses.replace(params, C_front=40000.0, C_rear=60000.0)
    assert under.K_understeer > 0
    df = make_df([10, 25], [5, 5])
    r_ss, r_kin = steady_state(df, under), kinematic(df, under)
    assert np.all(r_ss < r_kin)
    assert (r_ss[1] / r_kin[1]) < (r_ss[0] / r_kin[0])  # gap grows with speed


def test_bicycle_settles_to_steady_state():
    # constant speed + steer: after the transient it must match Eq 6-22
    df = make_df(15, 3, duration=5.0)
    r_bike = bicycle(df, params)
    r_ss = steady_state(df, params)
    assert np.isclose(r_bike[-1], r_ss[-1], rtol=0.01), (r_bike[-1], r_ss[-1])


def test_bicycle_yaw_builds_up_not_instant():
    # on corner entry the yaw rate needs time to build (that's the inertia)
    df = make_df(15, 3, duration=2.0)
    r_bike = bicycle(df, params)
    r_final = r_bike[-1]
    assert r_bike[1] < 0.5 * r_final          # nearly nothing right at turn-in
    assert np.isclose(r_bike[-1], r_final)    # settled by the end


def test_bicycle_bigger_inertia_slower():
    # bigger Iz -> slower build-up, same final value
    light = dataclasses.replace(params, yaw_inertia=80.0)
    heavy = dataclasses.replace(params, yaw_inertia=180.0)
    df = make_df(15, 3, duration=4.0)
    r_light, r_heavy = bicycle(df, light), bicycle(df, heavy)
    k = int(0.15 / 0.01)  # 0.15 s after turn-in
    assert r_light[k] > r_heavy[k]
    assert np.isclose(r_light[-1], r_heavy[-1], rtol=0.01)


def test_bicycle_parked_car_no_blowup():
    df = make_df(0.0, 10, duration=0.5)
    assert np.all(np.isfinite(bicycle(df, params)))
    assert np.allclose(bicycle(df, params), 0.0)


def test_load_sensitive_matches_steady_state_when_gentle():
    # at tiny lateral g there's no real load transfer to matter
    df = make_df(4, 1)
    r_ls, r_ss = load_sensitive(df, params), steady_state(df, params)
    assert np.isclose(r_ls[0], r_ss[0], rtol=0.01)


def test_load_sensitive_front_transfer_adds_understeer():
    # all transfer on the front axle -> front softens -> more understeer -> less yaw
    front_biased = dataclasses.replace(params, q_front=1.0)
    df = make_df(20, 6)
    assert load_sensitive(df, front_biased)[0] < steady_state(df, front_biased)[0]


def test_load_sensitive_rear_transfer_adds_oversteer():
    rear_biased = dataclasses.replace(params, q_front=0.0)
    df = make_df(20, 6)
    assert load_sensitive(df, rear_biased)[0] > steady_state(df, rear_biased)[0]


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"passed: {t.__name__}")
    print(f"\nall {len(tests)} tests passed")
