"""
Car parameters for the yaw rate models. SI units (m, kg, N, rad).

Sources:
  SPEC  - 2025 FSAE design spec sheet (car #216), copied from
          Sims-Data FullVehicleSim/yaw_rate_model/double_bicycle_model.py
  TIRE  - team tire fits in Sims-Data FullVehicleSim/TireModel
          (params-LC0-6.json, params-R20-7.json) at static tire loads
  GUESS - not measured yet, should be fit from data
"""

from dataclasses import dataclass

G = 9.81  # [m/s^2]


@dataclass
class CarParams:
    # Geometry (SPEC)
    wheelbase: float = 1.589989     # [m] L
    a: float = 0.8535               # [m] CG to front axle, 46.32% front
    b: float = 0.7365               # [m] CG to rear axle
    track_front: float = 1.234008   # [m]
    track_rear: float = 1.186       # [m]
    cg_height: float = 0.3048       # [m]

    # Mass (SPEC): 232 kg car + driver
    # other sources say 277-300 kg, using spec sheet value
    mass: float = 300.0             # [kg]

    # Yaw inertia (GUESS)
    # 658 in params.json5 is wrong, upper bound is m*a*b = 188.6.
    # typical is 0.6-0.8 of that, 130 is a placeholder
    yaw_inertia: float = 130.0      # [kg*m^2]

    # Axle cornering stiffness (TIRE)
    # front: Hoosier 16x6.0-10 LC0, fit LC0-6, 682 N/tire
    #        24.0 kN/rad per tire, 48.1 kN/rad axle
    # rear:  Hoosier 16x7.5-10 LC0 on car, closest fit is R20-7 (different compound), 790 N/tire
    #        28.5 kN/rad per tire, 56.9 kN/rad axle
    # rig numbers, peak mu ~2.9, fitted values will probably be lower
    C_front: float = 48078.0        # [N/rad]
    C_rear: float = 56934.0         # [N/rad]

    # Tire load sensitivity (TIRE)
    # b in Gillespie Eq 6-36: C_alpha' = a*Fz - b*Fz^2 (per tire), fit over 300-1400 N
    # rear value is unreliable, R20-7 fit is nearly linear in load
    k_load_front: float = 0.01567   # [1/(N*rad)]
    k_load_rear: float = 0.00071    # [1/(N*rad)]

    # Roll stiffness split (SPEC)
    # front share of lateral load transfer: 407.25 / (407.25 + 429.93) Nm/deg
    q_front: float = 0.487          # [-]

    # static axle loads [N]
    @property
    def W_front(self) -> float:
        return self.mass * G * self.b / self.wheelbase

    @property
    def W_rear(self) -> float:
        return self.mass * G * self.a / self.wheelbase

    # understeer gradient [rad/(m/s^2)]
    # K = (m/L) * (b/Cf - a/Cr), + understeer / - oversteer
    # current values: K = +6.2e-5 (~0.035 deg/g)
    @property
    def K_understeer(self) -> float:
        return (self.mass / self.wheelbase) * (self.b / self.C_front - self.a / self.C_rear)

    def __post_init__(self):
        assert abs(self.a + self.b - self.wheelbase) < 1e-3, "a + b must equal wheelbase"
        assert self.yaw_inertia < self.mass * self.a * self.b, "yaw inertia exceeds m*a*b"
