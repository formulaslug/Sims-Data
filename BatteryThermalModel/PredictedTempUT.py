import os
import sys
import runpy
import unittest
import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")  # the simulation calls plt.show()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARQUET = os.environ.get(
    "BATTERY_PARQUET",
    os.path.expanduser("~/Desktop/fs-data/FS-3/08102025/08102025Endurance1_FirstHalf.parquet"),
)


@unittest.skipUnless(os.path.exists(PARQUET), f"parquet not found: {PARQUET}")
class PredictedTemperatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)
        sys.path.insert(0, ROOT)
        argv = sys.argv
        sys.argv = ["sim", PARQUET]
        try:
            cls.g = runpy.run_path(os.path.join(HERE, "Simulation_FanBatteryThermalModel.py"))
        finally:
            sys.argv = argv
        cls.f = staticmethod(cls.g["predicted_temperature"])
        cls.t = cls.g["simTime"]
        cls.mean = cls.g["logCells"].mean(axis=(1, 2))
        print(f"\nData file: {PARQUET}")
        print(f"Simulated {len(cls.t)} steps, t = {cls.t[0]:.3f} to {cls.t[-1]:.3f} s")
        print(f"Mean pack temperature range: {cls.mean.min():.4f} to {cls.mean.max():.4f} C")

    def setUp(self):
        print(f"\n--- {self._testMethodName}: {self.shortDescription()}")

    def show(self, timestamp, actual, expected, passed):
        """Print one checked value; call before the assert so failures show too."""
        print(f"  t = {timestamp:10.3f} s | predicted = {actual:.6f} C | "
              f"expected {expected} | {'PASS' if passed else 'FAIL'}")

    def check_equal(self, timestamp, expected):
        actual = self.f(timestamp)
        diff = abs(actual - expected)
        self.show(timestamp, actual, f"{expected:.6f} C (diff {diff:.1e})", round(diff, 6) == 0)
        self.assertAlmostEqual(actual, expected, places=6)

    def check_between(self, timestamp, lo, hi):
        actual = self.f(timestamp)
        self.show(timestamp, actual, f"{lo:.6f} to {hi:.6f} C", lo <= actual <= hi)
        self.assertGreaterEqual(actual, lo)
        self.assertLessEqual(actual, hi)

    def test_returns_float(self):
        """Result is a plain Python float"""
        actual = self.f(10.0)
        self.show(10.0, actual, f"type float, got {type(actual).__name__}", isinstance(actual, float))
        self.assertIsInstance(actual, float)

    def test_start_is_ambient(self):
        """At t = 0 the pack is at ambient temperature"""
        self.check_equal(0.0, self.g["ambientTemp"])

    def test_matches_simulation_at_grid_points(self):
        """At simulation steps, the result equals the simulated mean"""
        for i in (0, 1, 100, len(self.t) // 2, len(self.t) - 1):
            self.check_equal(self.t[i], self.mean[i])

    def test_between_steps_close_to_neighbours(self):
        """Halfway between two steps, the result lies between them (+/- 0.001 C)"""
        for i in (10, 500, len(self.t) // 2):
            mid = (self.t[i] + self.t[i + 1]) / 2
            lo, hi = sorted((self.mean[i], self.mean[i + 1]))
            self.check_between(mid, lo - 1e-3, hi + 1e-3)

    def test_random_timestamps_finite_and_plausible(self):
        """50 random times give finite values within the simulated range (+/- 0.1 C)"""
        rng = np.random.default_rng(0)
        for ts in rng.uniform(0, self.t[-1], 50):
            self.assertTrue(np.isfinite(self.f(ts)))
            self.check_between(ts, self.mean.min() - 0.1, self.mean.max() + 0.1)

    def test_before_start_clamps_to_first_value(self):
        """A time before the start returns the first value"""
        self.check_equal(-100.0, self.mean[0])

    def test_after_end_clamps_to_last_value(self):
        """A time after the end returns the last value"""
        self.check_equal(self.t[-1] + 100.0, self.mean[-1])


if __name__ == "__main__":
    # stdout keeps the runner's messages in order with the printed values
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
