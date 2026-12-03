"""
Yaw rate models, from simplest to most physics.

Every model has the same shape:
    model(df, params) -> np.ndarray of yaw rate [rad/s]

df columns (from the loader, all SI):
    time   [s]    only needed by bicycle()
    speed  [m/s]  forward speed
    steer  [rad]  road wheel steer angle (steering ratio already applied)

Sign convention: positive steer = positive yaw rate = left turn (ISO, z up).
Flip the gyro channel in the loader if it uses z-down (SAE).
"""

import numpy as np
import pandas as pd

from params import CarParams

# Below this speed the slip-angle math divides by ~0, so we treat the car
# as quasi-parked and fall back to pure geometry.
V_MIN = 1.0  # [m/s]


def kinematic(df: pd.DataFrame, params: CarParams) -> np.ndarray:
    """
    Model 1: kinematic (low-speed) yaw rate.

        r = V * delta / L

    Assumes the tires don't slip, so the car follows pure geometry.
    Accurate at low speed, overpredicts at racing speed (understeer).
    """
    V = df["speed"].to_numpy()
    delta = df["steer"].to_numpy()
    return V * delta / params.wheelbase


def steady_state(df: pd.DataFrame, params: CarParams) -> np.ndarray:
    """
    Model 2: steady-state with understeer gradient (Gillespie Eq 6-22).

    In radians / SI form:

        r = V * delta / (L + K * V^2),   K = (m/L) * (b/Cf - a/Cr)

    With K = 0 (neutral steer) this is exactly the kinematic model.
    K > 0 (understeer): less yaw than kinematic as speed rises.
    K < 0 (oversteer): more yaw, blowing up at the critical speed.
    """
    V = df["speed"].to_numpy()
    delta = df["steer"].to_numpy()
    denom = params.wheelbase + params.K_understeer * V ** 2
    # Above the critical speed of an oversteering car the formula flips sign
    # and stops meaning anything; clamp so we return a big number, not garbage.
    denom = np.maximum(denom, 0.1 * params.wheelbase)
    return V * delta / denom


def bicycle(df: pd.DataFrame, params: CarParams) -> np.ndarray:
    """
    Model 3: dynamic bicycle model (2 states: sideslip beta, yaw rate r).

    Slip angles:        af = delta - beta - a*r/V,   ar = -beta + b*r/V
    Tire forces:        Fyf = Cf*af,  Fyr = Cr*ar
    Sideways:           m*V*(beta_dot + r) = Fyf + Fyr
    Tire moment:        Iz*r_dot = a*Fyf - b*Fyr

    Stepped forward in time with Euler integration, using the logged
    speed and steer at every step. Each logged step is split into smaller
    sub-steps when needed, since plain Euler blows up at low speed.
    In a steady corner this settles to exactly the steady_state() answer;
    the difference is corner entry, where yaw inertia makes the yaw rate
    build up over time.
    """
    t = df["time"].to_numpy(dtype=float)
    V_all = df["speed"].to_numpy(dtype=float)
    delta_all = df["steer"].to_numpy(dtype=float)

    m, Iz = params.mass, params.yaw_inertia
    a, b = params.a, params.b
    Cf, Cr = params.C_front, params.C_rear

    dt_all = np.diff(t, prepend=t[0])
    dt_all = np.clip(dt_all, 0.0, 0.1)  # guard against gaps in the log

    r_out = np.zeros_like(V_all)
    beta, r = 0.0, 0.0

    for i in range(len(V_all)):
        V, delta, dt = V_all[i], delta_all[i], dt_all[i]

        if V < V_MIN:
            # (quasi-)parked: no meaningful slip angles, use geometry
            beta, r = 0.0, V * delta / params.wheelbase
            r_out[i] = r
            continue

        # Euler only stays stable if each step is small compared to how fast
        # the car settles. At low speed the car settles very fast (the rates
        # below grow like 1/V), so a log at 35 Hz can blow up at 5 m/s.
        # Fix: split the logged step into enough small sub-steps.
        settle_rate = max((Cf + Cr) / (m * V), (a ** 2 * Cf + b ** 2 * Cr) / (Iz * V))
        n_sub = max(1, int(np.ceil(dt * settle_rate / 0.5)))
        h = dt / n_sub

        for _ in range(n_sub):
            beta_dot = (-(Cf + Cr) / (m * V) * beta
                        + ((b * Cr - a * Cf) / (m * V ** 2) - 1.0) * r
                        + Cf / (m * V) * delta)
            r_dot = ((b * Cr - a * Cf) / Iz * beta
                     - (a ** 2 * Cf + b ** 2 * Cr) / (Iz * V) * r
                     + a * Cf / Iz * delta)
            beta += beta_dot * h
            r += r_dot * h
        r_out[i] = r

    return r_out


def load_sensitive(df: pd.DataFrame, params: CarParams, n_iter: int = 4) -> np.ndarray:
    """
    Model 4: steady state + tire load sensitivity.

    Lateral load transfer per axle (Segers Eq 10.2, split front/rear by
    the roll stiffness fraction q_front):

        dFz_f = q_front     * m * ay * h / track_f
        dFz_r = (1-q_front) * m * ay * h / track_r

    Each axle's cornering stiffness drops with its own transfer
    (Gillespie Eq 6-40/6-44/6-45):

        C_eff = C - 2 * k_load * dFz^2      (k_load_front / k_load_rear)

    Front transfer -> more understeer, rear transfer -> more oversteer.
    ay depends on the yaw rate we're solving for (ay = V*r), so we
    iterate a few times: guess r, compute transfer, soften the tires,
    recompute r.
    """
    V = df["speed"].to_numpy()
    delta = df["steer"].to_numpy()
    m, L, h = params.mass, params.wheelbase, params.cg_height

    r = steady_state(df, params)  # starting guess

    for _ in range(n_iter):
        ay = V * r  # [m/s^2] steady-state lateral acceleration
        dFz_f = params.q_front * m * np.abs(ay) * h / params.track_front
        dFz_r = (1.0 - params.q_front) * m * np.abs(ay) * h / params.track_rear

        # soften each axle; never let it fall below 20% of static
        Cf_eff = np.maximum(params.C_front - 2.0 * params.k_load_front * dFz_f ** 2,
                            0.2 * params.C_front)
        Cr_eff = np.maximum(params.C_rear - 2.0 * params.k_load_rear * dFz_r ** 2,
                            0.2 * params.C_rear)

        K_eff = (m / L) * (params.b / Cf_eff - params.a / Cr_eff)
        denom = np.maximum(L + K_eff * V ** 2, 0.1 * L)
        # damped update: load transfer feeds back on itself (more yaw ->
        # more transfer -> softer tires -> more yaw), so step halfway
        # instead of jumping, or an oversteery setup can run away
        r = 0.5 * (r + V * delta / denom)

    return r
