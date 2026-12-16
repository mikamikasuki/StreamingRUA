"""Compare the first paired world with the archived contract grades and traces."""

import json
import unittest
from pathlib import Path

import numpy as np
from replay import measure, pair


class InsertionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = pair(1800, -1)
        cls.reference = json.loads(Path(__file__).with_name("reference.json").read_text())

    def test_pending_motion(self):
        a, b = self.traces["continue"], self.traces["hold"]
        np.testing.assert_array_equal(a[:520], b[:520])
        for h in [a, b]:
            self.assertEqual(h.shape, (1200, 30))
            self.assertTrue(np.isfinite(h).all())
            np.testing.assert_allclose(h[:, 0], np.arange(1, 1201) * 0.002, rtol=0, atol=1e-10)
            self.assertLessEqual(abs(np.diff(h[:, 1])).max(), 0.10000001)
            self.assertLessEqual(abs(np.diff(h[:, 2])).max(), 0.22000001)
            np.testing.assert_allclose(h[:611, 1], 0, atol=1e-12)
        np.testing.assert_allclose(b[520:611, 2], -40, atol=1e-10)
        self.assertLess(a[610, 2], -48.99)
        self.assertGreater(np.ptp(b[520:610, 5]), 0.001)

    def test_reference(self):
        for mode, h in self.traces.items():
            z = measure(h)
            r = self.reference[mode]
            for key in ("passed", "safe", "stable", "breach_before"):
                self.assertEqual(z[key], r[key])
            for key in ("peak", "peak_time", "minseat", "range_mm", "min_depth"):
                self.assertAlmostEqual(z[key], r[key], delta=1e-6, msg=f"{mode}: {key}")
            self.assertEqual(z["safe"], bool(np.max(h[:, 6]) <= 50 and np.max(h[:, 8]) <= 0.1))
            w = h[-75:]
            self.assertEqual(
                z["stable"],
                bool(
                    np.all(w[:, 7] >= 0.5)
                    and np.all(w[:, 5] <= -47)
                    and np.max(np.ptp(w[:, 3:6], axis=0)) < 0.6
                ),
            )
            print(
                f"{mode} peak {z['peak']:.9f} N, passed {z['passed']}, bitwise trace match {r['trace_sha256'] == z['trace_sha256']}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
