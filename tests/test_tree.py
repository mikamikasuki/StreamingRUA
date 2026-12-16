"""Checks for physical comparison and causal report valuation."""

import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product

from examples.reversal import layout, stream
from srua.tree import (
    Scenario,
    choice,
    comparison_stream,
    dominates,
    from_successes,
    leaf,
    optimal_value,
    reduce_tree,
)


def posterior_law(rows, dates):
    """Distribution of one or more goal posteriors, independently of the solver."""
    total = sum(row.weight for row in rows)
    counts = defaultdict(Counter)
    for row in rows:
        for t in dates:
            counts[row.reports[:t]][row.goal] += row.weight
    goals = sorted({row.goal for row in rows})
    laws = Counter()
    for row in rows:
        path = []
        for t in dates:
            c = counts[row.reports[:t]]
            path.append(tuple(F(c[g], sum(c.values())) for g in goals))
        laws[tuple(path)] += F(row.weight, total)
    return laws


class PhysicalComparison(unittest.TestCase):
    def test_terminal_inclusion(self):
        self.assertTrue(dominates(leaf("a", "b"), leaf("a")))
        self.assertTrue(dominates(leaf("a"), leaf()))
        self.assertFalse(dominates(leaf("a"), leaf("a", "b")))
        # Solving two goals with one action beats having to choose a goal.
        self.assertFalse(dominates(choice(leaf(0), leaf(1)), choice(leaf(0, 1))))

    def test_keep_the_choice_until_the_report(self):
        a, b = leaf("a"), leaf("b")
        late = choice(choice(a, b))
        early = choice(choice(a), choice(b))
        self.assertTrue(dominates(late, early))
        self.assertFalse(dominates(early, late))
        rows = [Scenario(z, (None, z)) for z in ("a", "b")]
        self.assertEqual(optimal_value(late, rows), 1)
        self.assertEqual(optimal_value(early, rows), F(1, 2))

    def test_maximal_children_and_equivalent_subtrees(self):
        a, b = leaf("a"), leaf("b")
        raw = choice(choice(a, leaf()), choice(a), choice(b), choice(b, a, leaf()))
        reduced = choice(choice(a, b))
        self.assertEqual(reduce_tree(raw), reduced)
        self.assertEqual(reduce_tree(reduced), reduced)
        self.assertTrue(dominates(raw, reduced))
        self.assertTrue(dominates(reduced, raw))
        self.assertEqual(reduce_tree(choice(choice(a), choice(leaf(), a))), choice(choice(a)))
        self.assertEqual(reduce_tree(choice(a, a)), choice(a))
        self.assertEqual(reduce_tree(choice(leaf())), choice(leaf()))

    def test_comparison_stream_on_small_trees(self):
        # Every nonempty menu of marks on two goals. Include forced moves
        # and two competing menus at date one, then compare all reduced types.
        marks = [leaf(), leaf(0), leaf(1), leaf(0, 1)]
        menus = [choice(*subset) for k in range(1, 5) for subset in combinations(marks, k)]
        trees = set()
        for k in (1, 2):
            for branches in combinations(menus, k):
                raw = choice(*branches)
                reduced = reduce_tree(raw)
                self.assertTrue(dominates(raw, reduced))
                self.assertTrue(dominates(reduced, raw))
                trees.add(reduced)
        failure = choice(choice(leaf()))
        self.assertIn(failure, trees)
        with self.assertRaises(ValueError):
            comparison_stream(failure)
        for source in trees - {failure}:
            law = comparison_stream(source)
            self.assertEqual(optimal_value(source, law), 1)
            for other in trees:
                self.assertEqual(dominates(other, source), optimal_value(other, law) == 1)

    def test_build_from_successes(self):
        paths = {
            "a": [("wait", "x"), ("commit", "x")],
            "b": [("wait", "y")],
            "c": [("commit", "x")],
            "d": [],
        }
        tree = from_successes(paths)
        self.assertEqual(tree, choice(choice(leaf("a"), leaf("b")), choice(leaf("a", "c"))))
        self.assertEqual(from_successes({"a": [()], "b": [()]}), leaf("a", "b"))
        self.assertEqual(from_successes({"a": []}, horizon=2), choice(choice(leaf())))
        with self.assertRaises(ValueError):
            from_successes({"a": []})
        with self.assertRaises(ValueError):
            from_successes({"a": [("wait",), ("wait", "x")]})
        with self.assertRaises(ValueError):
            from_successes(paths, horizon=1)
        with self.assertRaises(ValueError):
            from_successes(paths, horizon=-1)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            choice()
        with self.assertRaises(TypeError):
            choice("parcel")
        with self.assertRaises(ValueError):
            choice(leaf(), choice(leaf()))
        with self.assertRaises(ValueError):
            dominates(choice(leaf()), leaf())


class ReportValuation(unittest.TestCase):
    def test_exact_mass_and_no_decisions(self):
        rows = [
            Scenario("a", (), F(1, 3)),
            Scenario("a", (), F(1, 6)),
            Scenario("b", ()),
            Scenario("c", (), 3),
            Scenario("d", (), 0),
        ]
        result = optimal_value(leaf("a", "b"), iter(rows))
        self.assertIsInstance(result, F)
        self.assertEqual(result, F(1, 3))
        self.assertEqual(optimal_value(leaf(), rows), 0)

    def test_earlier_reports_remain_available(self):
        tree = choice(choice(leaf(0), leaf(1)))
        law = [Scenario(z, ((40, z), None)) for z in (0, 1)]
        self.assertEqual(optimal_value(tree, law), 1)

    def test_no_lookahead_matches_policy_enumeration(self):
        # A policy specifies a root action for each first report, then one
        # terminal action for each of the four possible public histories.
        menus = (("a", "b"), ("b", "c"))
        tree = choice(*(choice(*(leaf(z) for z in menu)) for menu in menus))
        law = [
            Scenario("a", (0, 0), 3),
            Scenario("b", (0, 0)),
            Scenario("c", (0, 1), 2),
            Scenario("b", (1, 0), 2),
            Scenario("a", (1, 1)),
            Scenario("c", (1, 1), 5),
        ]

        def score(policy):
            wins = 0
            for row in law:
                x, y = row.reports
                final_goal = menus[policy[x]][policy[2 + 2 * x + y]]
                wins += row.weight * (row.goal == final_goal)
            return F(wins, sum(r.weight for r in law))

        best = max(map(score, product((0, 1), repeat=6)))
        # The two opening report cells contribute 3 and 7 winning units.
        self.assertEqual(best, F(10, 14))
        self.assertEqual(optimal_value(tree, law), best)
        self.assertEqual(optimal_value(reduce_tree(tree), law), best)

    def test_advance_notice_with_identical_posterior_paths(self):
        # A fair forecast announces full revelation versus silence. The same
        # flag at date two comes too late to help choose the opening move.
        early, late = [], []
        for z, w in zip("LCR", (3, 2, 2)):
            for flag in (False, True):
                next_report = (flag, z if flag else None)
                early.append(Scenario(z, (flag, next_report), w))
                late.append(Scenario(z, (None, next_report), w))
        self.assertEqual(posterior_law(early, (1, 2)), posterior_law(late, (1, 2)))
        self.assertEqual(optimal_value(layout("L"), early), F(1, 2))
        self.assertEqual(optimal_value(layout("L"), late), F(3, 7))

    def test_reversal(self):
        a, b = stream("A"), stream("B")
        for law in (a, b):
            self.assertEqual(Counter(row.goal for row in law), {"L": 3, "C": 3, "R": 3})
        for t in (1, 2):
            self.assertEqual(posterior_law(a, (t,)), posterior_law(b, (t,)))
        self.assertNotEqual(posterior_law(a, (1, 2)), posterior_law(b, (1, 2)))
        la, lb = (optimal_value(layout("L"), rows) for rows in (a, b))
        ra, rb = (optimal_value(layout("R"), rows) for rows in (a, b))
        self.assertEqual((la, lb), (F(5, 9), F(2, 3)))
        self.assertEqual((ra, rb), (lb, la))
        self.assertEqual((lb - la) - (rb - ra), F(2, 9))

    def test_invalid_streams(self):
        tree = choice(leaf("a"))
        for law in ([], [Scenario("a", (None,), 0)], [Scenario("a", ())]):
            with self.assertRaises(ValueError):
                optimal_value(tree, law)
        with self.assertRaises(ValueError):
            Scenario("a", (), -1)
        for weight in (0.25, True):
            with self.assertRaises(TypeError):
                Scenario("a", (), weight)
        with self.assertRaises(TypeError):
            Scenario("a", "ready")
        with self.assertRaises(TypeError):
            Scenario("a", ([],))


if __name__ == "__main__":
    unittest.main()
