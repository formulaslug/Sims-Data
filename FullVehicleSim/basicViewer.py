import matplotlib.pyplot as plt  # noqa: N999
import numpy as np
import polars as pl

df = pl.read_parquet("FullVehicleSim/simulation_output.parquet")
df = pl.read_parquet(r"C:\Users\Goob\AppData\Local\Temp\claude\db89a32ba1b302d6\368fa14e-4668-4d42-9483-a5fcad425b5b\scratchpad\run15\out.parquet")
t = df["time"]

dfReal = pl.read_parquet("../fs-data/FS-3/03162026/2_steeper_regen_curve.parquet").interpolate().fill_null(strategy="forward").fill_null(strategy="backward")
dfReal["Time_ms"][-1]

[x for x in dfReal.columns if "IZZE" in x]



df.columns  # noqa: B018
rpm_err = np.abs(dfReal["SME_TRQSPD_Speed"] - df["motorRPM"][:dfReal["SME_TRQSPD_Speed"].shape[0]])

plt.scatter(df["posX"], df["posY"], c=df["steerAngle"], s=0.5)
plt.scatter(df["posX"][:dfReal["SME_TRQSPD_Speed"].shape[0]], df["posY"][:dfReal["SME_TRQSPD_Speed"].shape[0]], c=rpm_err, s=0.5)
plt.colorbar()
plt.axis("equal")
plt.show()

plt.plot(t, df["throttle"]*300, label="throttle")
plt.plot(t, df["brakePressureFront"], label="brakesF")
plt.plot(t, df["netForce"], label="netForce")
plt.plot(t, df["motorForce"], label="motorForce")
plt.plot(t, df["motorTorque"], label="motorTorque")
# plt.plot(t, df["motorRPM"], label="motorRPM")
plt.plot(t, df["speed"], label="speed")
plt.legend()
plt.show()

plt.plot(dfReal["Time_ms"]/1000, dfReal["TPERIPH_BR_DATA_WHEELSPEED"])
plt.show()

plt.plot(dfReal["Time_ms"]/1000, dfReal["SME_TRQSPD_Speed"], label="Real RPM")
plt.plot(dfReal["Time_ms"]/1000, dfReal["TPERIPH_BR_DATA_WHEELSPEED"]*3.25, label="BR")
plt.plot(dfReal["Time_ms"]/1000, dfReal["TPERIPH_BL_DATA_WHEELSPEED"]*3.25, label="BL")
plt.plot(dfReal["Time_ms"]/1000, dfReal["TPERIPH_FR_DATA_WHEELSPEED"]*3.25, label="FR")
plt.plot(dfReal["Time_ms"]/1000, dfReal["TPERIPH_FL_DATA_WHEELSPEED"]*3.25, label="FL")
plt.plot(t, df["motorRPM"], label="Simulated RPM")
plt.legend()
plt.xlabel("Time (s)")
plt.ylabel("RPM")
plt.show()


fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True)

ax1.plot(dfReal["Time_ms"]/1000 - 0.7, dfReal["VDM_GPS_SPEED"]*1.609/3.6, label ="gps speed")
ax1.plot(t, df["speed"], label ="sim speed")
ax2.plot(t, df["throttle"]*300, label="throttle")
ax2.plot(t, df["brakePressureFront"], label="brakesF")
ax2.plot(t, df["netForce"]/10, label="netForce/10")
ax2.plot(t, df["motorForce"]/10, label="motorForce/10")
ax2.plot(t, df["motorTorque"], label="motorTorque")
ax3.plot(dfReal["Time_ms"]/1000, dfReal["SME_TEMP_FaultCode"], label="Fault Code")
ax3.plot(dfReal["Time_ms"]/1000, dfReal["SME_TRQSPD_Torque"], label="Torque")
ax1.legend()
ax2.legend()
ax3.legend()
fig.show()


fig, ax1 = plt.subplots(1, 1)
ax1.plot(dfReal["Time_ms"]/1000 - 0.7, dfReal["VDM_GPS_SPEED"]*1.609/3.6, label ="gps speed")
ax1.plot(t, df["speed"], label ="sim speed")
fig.show()

fig, ax1 = plt.subplots(1, 1)
ax1.plot(t, df["yawAngle"]%(2*np.pi), label ="yaw angle")
ax1.plot(t, df["yawRate"], label ="yaw rate")
ax1.plot(t, df["yawAcceleration"], label ="yaw accel")
ax1.legend()
fig.show()


from FullVehicleSim.Mech.braking import brakeTransferCoeff
from FullVehicleSim.paramLoader import brakeAirSpeedData, brakeCoeffData


def otherBrakeTransferCoeff(speed:float) -> float:
    # Interpolate the heat transfer coefficient based on air speed
    return np.interp(speed, brakeAirSpeedData, brakeCoeffData) #type: ignore Function says it returns an array but it just returns a scalar

plt.plot(t, brakeTransferCoeff(df["speed"]))
plt.plot(t, df["speed"])
plt.plot(t, df["frontBrakeTemperature"])
plt.plot(t, df["rearBrakeTemperature"])
plt.show()

x = np.linspace(0, 100, 10000)
plt.plot(x, brakeTransferCoeff(x))
plt.plot(x, otherBrakeTransferCoeff(x))
plt.show()

plt.plot(t, df["frontBrakeHeating"])
plt.plot(t, df["frontBrakeCooling"])
plt.show()


for i in range(1, 4):
    plt.plot(dfReal["Time_ms"]/1000, dfReal[f"IZZE_BRAKETEMP_S1_CH{i}"], label = f"IZZE_BRAKETEMP_S1_CH{i}")
plt.plot(t, df["frontBrakeTemperature"], label = "front brake temp")
plt.legend()
plt.show()

from scipy.differentiate import derivative
from scipy.interpolate import CubicSpline

a = derivative(CubicSpline(dfReal["Time_ms"]/1000, np.convolve(dfReal[f"IZZE_BRAKETEMP_S1_CH{1}"], [1/91]*91, mode="same")), (dfReal["Time_ms"]/1000))
plt.plot(dfReal["Time_ms"]/1000, dfReal[f"IZZE_BRAKETEMP_S1_CH{1}"])
plt.plot(dfReal["Time_ms"]/1000, np.convolve(a.df, [1/21]*21, mode="same"))
plt.show()

# fig = plt.figure()
# ax = fig.add_subplot(projection="3d")
# ax.scatter(dfReal["VDM_GPS_SPEED"]*1.609/3.6, )

plt.scatter(dfReal["VDM_GPS_SPEED"]*1.609/3.6 ,np.convolve(a.df, [1/21]*21, mode="same") / (dfReal[f"IZZE_BRAKETEMP_S1_CH{1}"] - 20), s=0.5)
plt.show()

plt.plot(dfReal["Time_ms"]/1000, np.convolve(dfReal[f"IZZE_BRAKETEMP_S1_CH{1}"], [1/91]*91, mode="same"))
plt.plot(dfReal["Time_ms"]/1000, dfReal[f"IZZE_BRAKETEMP_S1_CH{1}"])
plt.show()