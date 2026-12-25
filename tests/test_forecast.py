import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("numpy"), "numpy is not installed")
class ForecastTests(unittest.TestCase):
    def test_layout_limit_when_reusing_results(self):
        import numpy as np

        root = Path(__file__).resolve().parents[1]
        with np.load(root / "data/streaming/forecast_outcomes.npz") as outcomes:
            completed = outcomes["completed"][:2]

        with tempfile.TemporaryDirectory() as out:
            previous: list[object] = []
            for count in (1, 2, 1):
                with self.subTest(layouts=count):
                    env = dict(
                        os.environ,
                        STREAMINGRUA_OUT=out,
                        LAYOUTS=str(count),
                        WORKERS="1",
                    )
                    table = subprocess.check_output(
                        [sys.executable, "forecast.py", "evaluate"],
                        cwd=root / "experiments/streaming",
                        env=env,
                        text=True,
                        timeout=60,
                    )
                    rates = np.loadtxt(table.splitlines(), skiprows=1)[:, 1:]
                    np.testing.assert_array_equal(
                        rates, 100 * completed[:count].mean(0)
                    )

                    # A smaller run must leave the extra rows available for later runs.
                    cached = json.loads(
                        (Path(out) / "forecast/chunks/720000.json").read_text()
                    )
                    self.assertEqual(len(cached), max(count, len(previous)))
                    self.assertEqual(cached[: len(previous)], previous)
                    previous = cached
