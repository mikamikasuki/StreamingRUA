import itertools
import random
import unittest

from srua.tree import Scenario, from_successes, optimal_value
from srua.windows import MotionLimits, common_prefixes, handoff_bounds, observed_runs


class WindowTests(unittest.TestCase):
    def test_all_binary_paths(self):
        paths = list(itertools.product("ab", repeat=2))
        menus = [[p for i, p in enumerate(paths) if mask & (1 << i)] for mask in range(16)]
        for left, right in itertools.product(menus, repeat=2):
            worlds = dict(L=left, R=right)
            tree = from_successes(worlds, horizon=2)
            for tick in range(3):
                stream = [Scenario(g, (None,) * tick + (g,) * (2 - tick)) for g in worlds]
                self.assertEqual(tick in common_prefixes(worlds), optimal_value(tree, stream) == 1)

    def test_empty_and_missing(self):
        self.assertEqual(common_prefixes({"A": [], "B": [(1,)]}), {})
        with self.assertRaises(ValueError):
            common_prefixes({"A": [(1,)], "B": [(1, 2)]})
        self.assertEqual(
            observed_runs({2: True, 3: True, 4: False, 5: True, 7: True}), [(2, 3), (5, 5), (7, 7)]
        )

    def test_closed_form(self):
        m = MotionLimits(0.01, 0.45, 4.6)
        rng = random.Random(310)
        for _ in range(100):
            v, n = rng.uniform(-0.45, 0.45), rng.randrange(100)
            expected = 0.01 * sum(min(0.45, v + j * 0.046) for j in range(1, n + 1))
            self.assertAlmostEqual(expected, m.advance(v, n))

    def test_exclusion(self):
        m = MotionLimits(1.0, 2.0, 1.0)
        # At tick 1, maximum displacement to tick 4 is 5. At tick 2 it is 3.
        self.assertEqual(m.first_exclusion([0, 0, 0, 0], {4: 5}), 2)
        self.assertIsNone(m.first_exclusion([0, 0, 0, 0], {4: 5, 6: 5}))
        for p in [[0, 3], [0, 1, -1], [0, float("nan")]]:
            with self.assertRaises(ValueError):
                m.first_exclusion(p, {4: 5})

    def test_paired_bound(self):
        self.assertEqual(
            handoff_bounds([False] * 4, [True, False, False, False], [False, True, True, False]),
            (0.25, 0.5),
        )
        with self.assertRaises(ValueError):
            handoff_bounds([False], [True], [True])
