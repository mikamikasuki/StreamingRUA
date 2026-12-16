"""Finite physical choice trees with exogenous, remembered reports."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from typing import ClassVar, TypeAlias

__all__ = [
    "Choice",
    "Leaf",
    "Scenario",
    "Tree",
    "choice",
    "comparison_stream",
    "dominates",
    "from_successes",
    "leaf",
    "optimal_value",
    "reduce_tree",
]


@dataclass(frozen=True, slots=True)
class Leaf:
    """Terminal mark containing every goal satisfied by one trajectory."""

    goals: frozenset[Hashable]
    depth: ClassVar[int] = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "goals", frozenset(self.goals))


@dataclass(frozen=True, slots=True)
class Choice:
    """Unordered menu of possible continuations with a common horizon."""

    children: frozenset[Tree]
    depth: int = field(init=False)

    def __post_init__(self) -> None:
        children = frozenset(self.children)
        if not children:
            raise ValueError("a decision needs at least one child")
        if not all(isinstance(child, (Choice, Leaf)) for child in children):
            raise TypeError("children must be trees")
        depths = {child.depth for child in children}
        if len(depths) != 1:
            raise ValueError("children must have equal depth")
        object.__setattr__(self, "children", children)
        object.__setattr__(self, "depth", depths.pop() + 1)


Tree: TypeAlias = Leaf | Choice


def leaf(*goals: Hashable) -> Leaf:
    """Mark a terminal path. An empty mark represents failure."""
    return Leaf(frozenset(goals))


def choice(*children: Tree) -> Choice:
    """Add a decision date, retaining even a forced move."""
    return Choice(frozenset(children))


def from_successes(
    successes: Mapping[Hashable, Iterable[Sequence[Hashable]]],
    *,
    horizon: int | None = None,
) -> Tree:
    """Build a tree from successful action sequences indexed by goal.

    Use the same action identifier at a shared prefix only for the same
    physical action. All paths must have equal length. A trajectory listed
    for several goals yields one leaf marked with all of them. Specify the
    horizon if every goal has an empty list of successful trajectories.
    """
    if not successes:
        raise ValueError("supply at least one goal")
    if horizon is not None and (type(horizon) is not int or horizon < 0):
        raise ValueError("horizon must be a nonnegative integer")

    class Prefix:
        def __init__(self) -> None:
            self.moves: dict[Hashable, Prefix] = defaultdict(Prefix)
            self.goals: set[Hashable] = set()

        def freeze(self) -> Tree:
            if self.moves:
                return choice(*(child.freeze() for child in self.moves.values()))
            return leaf(*self.goals)

    root = Prefix()
    for goal, paths in successes.items():
        for path in paths:
            if horizon is None:
                horizon = len(path)
            if len(path) != horizon:
                raise ValueError("successful paths must share the same horizon")
            prefix = root
            for action in path:
                prefix = prefix.moves[action]
            prefix.goals.add(goal)

    if horizon is None:
        raise ValueError("specify horizon when no trajectory succeeds")
    if root.moves or root.goals:
        return root.freeze()
    failure: Tree = leaf()
    for _ in range(horizon):
        failure = choice(failure)
    return failure


def _order() -> Callable[[Tree, Tree], bool]:
    """Memoize subtree comparisons within one operation."""

    @cache
    def covers(stronger: Tree, weaker: Tree) -> bool:
        if isinstance(stronger, Leaf) and isinstance(weaker, Leaf):
            return stronger.goals >= weaker.goals
        if isinstance(stronger, Choice) and isinstance(weaker, Choice):
            return all(any(covers(s, w) for s in stronger.children) for w in weaker.children)
        raise ValueError("trees must have equal depth")

    return covers


def dominates(stronger: Tree, weaker: Tree) -> bool:
    """Whether stronger can causally match every choice in weaker.

    Both trees must use the same decision dates and goal labels. Only the
    number of dates can be checked here. Raw and reduced trees are accepted.
    """
    if stronger.depth != weaker.depth:
        raise ValueError("trees must have equal depth")
    return _order()(stronger, weaker)


def reduce_tree(tree: Tree) -> Tree:
    """Return the distinct maximal child types at every decision."""
    covers = _order()

    @cache
    def reduce_node(node: Tree) -> Tree:
        if isinstance(node, Leaf):
            return node
        # Equality after recursive reduction identifies equivalent types.
        candidates = frozenset(reduce_node(child) for child in node.children)
        return Choice(
            frozenset(
                child
                for child in candidates
                if not any(other != child and covers(other, child) for other in candidates)
            )
        )

    return reduce_node(tree)


@dataclass(frozen=True, slots=True)
class Scenario:
    """One atom of a joint law over the hidden goal and public report tape.

    The first report is available before the first decision. Use one
    hashable symbol per date, including a symbol for silence. Weights are
    nonnegative integers or fractions and need not sum to one.
    """

    goal: Hashable
    reports: tuple[Hashable, ...]
    weight: int | Fraction = 1

    def __post_init__(self) -> None:
        if isinstance(self.reports, (str, bytes)):
            raise TypeError("use a tuple of reports, e.g. ('ready',)")
        reports = tuple(self.reports)
        hash(self.goal)
        hash(reports)
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, Fraction)):
            raise TypeError("use an integer or Fraction weight")
        if self.weight < 0:
            raise ValueError("negative scenario weight")
        object.__setattr__(self, "reports", reports)


class _History:
    """A node in the trie of observable prefixes."""

    def __init__(self) -> None:
        self.next: dict[Hashable, _History] = defaultdict(_History)
        self.mass: dict[Hashable, Fraction] = defaultdict(Fraction)


def optimal_value(tree: Tree, scenarios: Iterable[Scenario]) -> Fraction:
    """Maximize completion over causal policies using exact rational mass.

    Reports are exogenous. All scenarios with the same observed prefix must
    receive the same action at that prefix. Missing goals count as failures.
    """
    root = _History()
    total = Fraction()
    for row in scenarios:
        if len(row.reports) != tree.depth:
            raise ValueError("expected one report per decision")
        if not row.weight:
            continue
        history = root
        for symbol in row.reports:
            history = history.next[symbol]
        history.mass[row.goal] += row.weight
        total += row.weight
    if not total:
        raise ValueError("total scenario weight must be positive")

    @cache
    def win(node: Tree, prefix: _History) -> Fraction:
        if isinstance(node, Leaf):
            return sum((prefix.mass.get(z, Fraction()) for z in node.goals), Fraction())
        # Each report permits one decision shared by all its future suffixes.
        return sum(
            (
                max(win(child, observed) for child in node.children)
                for observed in prefix.next.values()
            ),
            Fraction(),
        )

    return win(tree, root) / total


def comparison_stream(tree: Tree) -> tuple[Scenario, ...]:
    """Construct a finite stream testing dominance of the given source.

    Sample a successful reduced path and a goal in its leaf mark uniformly
    over all such pairs. Reveal one edge per date. A candidate tree scores
    one exactly when it dominates the source. A source with no successes is
    dominated by every tree of equal depth and has no such test stream.
    """
    rows = []

    def visit(node: Tree, reports: tuple[Hashable, ...]) -> None:
        if isinstance(node, Leaf):
            rows.extend(Scenario(z, reports) for z in node.goals)
        else:
            for child in node.children:
                # At a reduced node the child type uniquely labels an edge.
                visit(child, reports + (child,))

    visit(reduce_tree(tree), ())
    if not rows:
        raise ValueError("a comparison stream requires a successful path")
    return tuple(rows)
