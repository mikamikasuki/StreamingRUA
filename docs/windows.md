# Which clock are you trying to measure?

Start with a complete task contract. Include the deadline, force history, forbidden contacts and terminal dwell. A pose can be restored after a force limit has already been crossed.

## When could one prefix still serve every world?

```python
from srua.tree import from_successes, reduce_tree
from srua.windows import common_prefixes

paths = {
    "left":  [("approach", "left"), ("left", "hold")],
    "right": [("approach", "right")]
}
tree = reduce_tree(from_successes(paths))
assert common_prefixes(paths)[1] == frozenset({("approach",)})
assert max(common_prefixes(paths)) == 1
```

Before tick 1 the arm must make one decision that works for both destinations. At tick 1 a report identifies the destination, so each world can use a different final action. At tick 2 both actions have already been executed. The common prefix is gone.

The key is to intersect feasible **prefixes**, not just count feasible worlds. For deterministic public dynamics with no earlier information and full revelation at a tick, the test is necessary and sufficient in the enumerated menu. A legal policy supplies one shared prefix. Conversely, append one successful continuation per revealed world to any shared prefix. Include goals with zero successes. If two histories receive different observations before the reveal, use [history-conditioned optimization](trees.md).

## When does a specific controller succeed?

```python
from srua.windows import observed_runs

assert observed_runs({80: True, 82: False, 84: True, 86: True}, step=2) == [(80, 80), (84, 86)]
```

Copy the same simulator state, hold the instruction fixed and vary its application time. Keep the full set of tested passing runs. A controller forced to act immediately may fail at one time and succeed later. Missing samples break runs. A single failed continuation cannot establish physical impossibility.

## When can every controller be ruled out?

Orient a coordinate toward the desired target. For each possible entry tick supply a **necessary** minimum coordinate. Use backward-difference speeds on the same grid as the contract.

```python
from srua.windows import MotionLimits

limits = MotionLimits(dt=0.1, speed=1, acceleration=5)
x = [0., 0., 0., 0.]
assert limits.first_exclusion(x, {4: .2}) == 2
assert limits.first_exclusion(x, {4: .2, 6: .2}) is None
```

Given position $p$ and signed velocity $u$, the largest coordinate after $n$ samples in the scalar relaxation is

$$p + d\sum_{j=1}^n \min(V,u+jAd).$$

Each term bounds the next signed velocity under speed cap $V$, acceleration cap $A$ and step $d$. Along a legal prefix, the best reachable extent at any fixed entry time cannot increase. The solver searches for the first measured tick at which **every** allowed entry requires a larger coordinate. On a real arm this tick is an upper bound on the last opportunity. A missing exclusion leaves feasibility open. Check force history and earlier contract violations separately. A missing entry time, an underestimated speed bound or an unmodeled way to move the target can invalidate the certificate.

[The interception adapter](../scripts/closure.py) derives the entry ticks from sampled free fall, expands the mouth by the allowed tilt, and tests each member separately. It also bounds the separation of two continuations after a common approach. For a reversal, losing one of two targets still allows one catch in four. The task score need not jump to zero.

## What is left to gain?

```python
from srua.windows import handoff_bounds

lo, hi = handoff_bounds([False]*64, [True]*56+[False]*8, [False]*64)
assert (lo, hi) == (0.875, 1.0)
```

Use identical histories for direct execution, an alternative deployable controller and prior breach flags. If their mean grades are $D,G$ and the breach frequency is $B$, the gain of the optimal continuation over direct execution lies in $[\max(0,G-D),1-B-D]$. These are deterministic bounds on this panel. Choosing a successful continuation separately for each hidden goal with hindsight would inflate the lower bound.

## Input format

Run `python -m srua examples/task.json`. The file contains three independent examples and any one section can be used on its own.

* `successes` maps every goal to its list of successful, equal-length action sequences. Use one symbol per decision, including forced actions. If all lists are empty, supply `horizon`. The optional `streams` field maps names to lists of scenarios with a goal, a report symbol per date and optional nonnegative weight. Use strings like `"1/3"` for exact fractions. A null report means silence.
* `grades` maps integer ticks to booleans. `step` sets the tested tick spacing.
* `motion` contains `dt`, `speed`, `acceleration`, `positions` and `targets`. Each target maps future entry ticks to minimum coordinates. Use consistent units. Supply a separate signed projection when targets require different axes.
