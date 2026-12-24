import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np

    from streamingrua import Stream, StreamingRUA, choose_margin, construct, filter_command


@unittest.skipUnless(find_spec("numpy"), "numpy is not installed")
class StreamingTests(unittest.TestCase):
    def planner(self):
        return Stream([[0.0], [2.0]], [0.5, 0.5], [[0, 0], [0, 1]], 1.0, 0.2)

    def test_both_requests_stay_reachable(self):
        targets, history = np.array([[-1.8], [1.8]]), np.array([[0, 0, 0, 0], [0, 0, 1, 1]])
        for request in (0, 1):
            agent, y = StreamingRUA(targets, [0.6, 0.4], history, 1.0, 0.2), np.zeros(1)
            for t in range(4):
                y = y + agent.plan(t, history[request, t], y).command
            self.assertLessEqual(abs(y[0] - targets[request, 0]), 0.2 + 1e-9)

    def test_separation_law(self):
        # Two commands remain after the report, so a pair at 2h + 2Q = 4.4 is the limit.
        history = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])
        for gap, value in ((4.39, 1.0), (4.41, 0.6)):
            motion = construct(np.zeros(1), [[-gap / 2], [gap / 2]], [0.6, 0.4], history, 1.0, 0.2)
            self.assertAlmostEqual(motion.value, value)

    def test_incremental_matches_construction(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            z, p = rng.uniform(-4, 4, (5, 2)), rng.dirichlet(np.ones(5))
            history = np.zeros((5, 6), int)
            history[:, 3:] = np.arange(5)[:, None]
            full = construct(np.zeros(2), z, p, history, 1.0, 0.3)
            live = StreamingRUA(z, p, history, 1.0, 0.3).plan(0, 0, np.zeros(2))
            self.assertAlmostEqual(full.value, live.value)

    def test_filter(self):
        kept = filter_command(self.planner(), 1, 0, [0.0], [0.0])
        self.assertEqual(kept.status, "preserved")
        changed = filter_command(self.planner(), 1, 0, [0.0], [1.0], reserve=0.05)
        self.assertEqual(changed.status, "modified")
        self.assertAlmostEqual(changed.command[0], 0.15)

    def test_margin_example_of_the_paper(self):
        rule = choose_margin([0.0], [1.0], [0.0], [[0.0]], [[2.0]], [0.5])
        self.assertAlmostEqual(rule.radius, 1.0)
        self.assertAlmostEqual(rule.original, 0.5)


if __name__ == "__main__":
    unittest.main()
