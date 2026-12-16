# Physical choice trees

A tree specifies which choices a physical prefix keeps open until each decision.
A report stream specifies what the controller knows when it chooses. The
solver returns the optimal probability of completing the hidden request.

## Two goals and a late report

Suppose a robot can reach either of two parcels. The first design must commit
before it hears the goal. The second can wait until the next report.

```python
from fractions import Fraction
from srua.tree import Scenario, choice, dominates, leaf, optimal_value

a, b = leaf("a"), leaf("b")
commit = choice(choice(a), choice(b))
wait = choice(choice(a, b))
reports = [Scenario(z, (None, z)) for z in ("a", "b")]

assert optimal_value(commit, reports) == Fraction(1, 2)
assert optimal_value(wait, reports) == 1
assert dominates(wait, commit)
assert not dominates(commit, wait)
```

Read each `choice` as a decision after an observation. The outermost one
comes first. A menu with one child records a forced move and keeps that date
in the timeline. Both trees above have two decision dates. A report after
the final action cannot affect completion and can be omitted.

## Represent a task

- `leaf(*goals)` marks all requests satisfied by one finished trajectory.
  Use `leaf()` for failure. A mark such as `leaf("a", "b")` means one
  trajectory succeeds under either request.
- `choice(*children)` groups feasible actions at the same physical prefix.
  Supply at least one child and give all children equal depth. Pad an
  absorbing failure with forced moves to the end of the horizon.
  Menus are unordered and merge exact duplicates.
- `Scenario(goal, reports, weight=1)` describes one possible joint outcome.
  Use a tuple of hashable observations with one element per decision.
  Include silence, arrival times and any observable forecast. For example,
  `(None, (160, "left"))` means silence followed by a timestamped report.
  The goal is hidden unless observations reveal it. Include impossible
  requests in the law if they can occur. Their mass earns zero.
- `optimal_value(tree, scenarios)` accepts an iterable of scenarios and
  returns a `fractions.Fraction`. Weights may be nonnegative integers or
  fractions with positive total. Counts, unequal probabilities and repeated
  rows are supported. Use `Fraction("0.1")` for an exact decimal weight.

The physical state and its evolution must be deterministic and public.
Include the memory needed to grade the full path when enumerating feasible
actions. The hidden goal affects the grade only. Reports may depend on the
goal and on earlier reports, but their joint law must be independent of
control. An action-dependent sensor requires a model of how actions change
observations.

The solver uses the supplied tree. If it contains only verified feasible
motions, the result gives a lower bound for the full plant. An upper bound
requires a tree that covers every legal continuation at each prefix.

## Build a tree from successful trajectories

If your simulator enumerates successful action sequences by goal,
`from_successes` accepts the same mapping as `srua.windows.common_prefixes`.
A shared action prefix must identify the same physical motion for every
goal. Use a different action label if two controls can lead to different
states from the same prefix.

```python
from srua.tree import choice, from_successes, leaf

paths = {
    "a": [("wait", "go left")],
    "b": [("wait", "go right")],
}
assert from_successes(paths) == choice(choice(leaf("a"), leaf("b")))
```

Every trajectory must have one action per decision. An identical path
listed under several goals produces a leaf with all those marks. Include
a goal with no known successes as an empty list. If every list is empty,
pass `horizon` explicitly. The builder omits actions with no winning
continuation, which leaves the optimum unchanged. With incomplete path
coverage a missing branch can still be physically feasible.

## What the controller knows

The controller remembers the full report history. For every observed
prefix, the solver chooses one action for all scenarios sharing that prefix.
Two signals with identical current goal probabilities can predict different
future reports. Give them different symbols whenever the controller can
distinguish them.

Let \(F(v,h)\) be winning weight at physical node \(v\) after the earlier
reports \(h\), before the next report. At a leaf, sum the weights with
history \(h\) whose goal belongs to its mark. Otherwise, for each possible
next observation \(m\), choose the best child after observing it.

\[
F(v,h)=\sum_{m}\max_{u\in v} F(u,hm).
\]

Divide the root weight by the total scenario weight. This evaluates each
physical subtree and report prefix together, caching repeated pairs.
Maximizing separately for every complete scenario would let early actions
use future reports.

## Compare two designs

Use the same goal labels and decision dates for both trees. The library
checks equal depth. Align the actual dates before comparing.

```python
from srua.tree import choice, comparison_stream, leaf, optimal_value, reduce_tree

a, b = leaf("a"), leaf("b")
commit = choice(choice(a), choice(b))
wait = choice(choice(a, b))

assert reduce_tree(choice(choice(a), choice(a, b))) == wait
test = comparison_stream(wait)
assert optimal_value(wait, test) == 1
assert optimal_value(commit, test) < 1
```

`dominates(stronger, weaker)` asks whether the stronger tree can match
every weaker action with a single action that covers all its continuations.
At a leaf, coverage means inclusion of all winning goals. At a decision,
each child in the weaker tree needs a covering child in the stronger one.
The matching child can depend on the chosen action and earlier history.
It must be selected before the next report.

`reduce_tree(tree)` first reduces each child, merges equal types and
retains only maximal children under this order. It preserves depth and
optimal value for every finite exogenous stream. The reduced tree describes
available choices. Keep a separate mapping to executable motions if you
need to dispatch a policy.

`comparison_stream(source)` constructs a finite test of dominance. It
weights every successful path and goal pair in the reduced source equally
and announces one edge per date. Each report uses the corresponding
immutable child type as the edge label. The source scores one. A candidate
scores one exactly when it dominates the source. A lower score exhibits a
stream on which it loses. A source with no successful trajectory is
dominated by every tree of the same depth and raises `ValueError` when
asked for a test. Direct comparison avoids enumerating all paths.

## Three parcels

Run the example from the repository root.

```sh
PYTHONPATH=src python3 examples/reversal.py
```

Each stream has nine equally weighted cases. The goal is uniform over L, C
and R. Four cases favor L with conditional probabilities (1/2, 1/4, 1/4),
four favor R with the reflected probabilities, and the last reveals C.
After a left-heavy report, A reveals the goal. B leaves a uniform triple
unresolved and reveals L in the remaining case. The roles reverse on a
right-heavy report. The goal posterior distributions agree separately at
each date. Their joint distributions across dates differ.

| Isolated parcel | Stream A | Stream B | B minus A |
| --- | ---: | ---: | ---: |
| L | 5/9 | 2/3 | 1/9 |
| R | 2/3 | 5/9 | −1/9 |

With L isolated the arm can commit to L or preserve the choice between C
and R. On a right-heavy report, B lets the arm resolve that pair, winning
three of the four cases. A wins two. Both streams win two left-heavy cases
and the case that reveals C. Moving C to the other side exchanges the
roles, changing B's advantage by 2/9.
