"""Three distinct questions: common prefixes, witnessed schedules and exclusions."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import floor, isfinite


def common_prefixes(successes: Mapping[Hashable, Iterable[Sequence[Hashable]]]):
    """Map each feasible reveal tick to the surviving shared action prefixes.

    One key per hidden world. Each path is a full successful action sequence.
    The world is revealed just before action t, with no informative earlier
    observations. Worlds must include those with no successes (empty iterable).
    Exact only for an exhaustive equal-horizon deterministic menu.
    """
    if not successes:
        raise ValueError("At least one world is required")
    paths = [{tuple(path) for path in group} for group in successes.values()]
    horizons = {len(path) for group in paths for path in group}
    if len(horizons) > 1:
        raise ValueError("Use a common clock. Pad terminal paths with idle actions.")
    if not all(paths):
        return {}
    keep = {}
    for tick in range(horizons.pop() + 1):
        prefixes = set.intersection(*({p[:tick] for p in group} for group in paths))
        if not prefixes:
            break
        keep[tick] = frozenset(prefixes)
    return keep


def observed_runs(grades: Mapping[int, bool], *, step=1):
    """Inclusive pass runs at the tested spacing. Never fill missing ticks."""
    if type(step) is not int or step <= 0:
        raise ValueError("step must be a positive integer")
    runs = []
    for tick, ok in sorted(grades.items()):
        if type(tick) is not int or tick < 0 or type(ok) is not bool:
            raise ValueError("Use nonnegative integer ticks and boolean outcomes")
        if ok:
            if runs and tick == runs[-1][1] + step:
                runs[-1] = (runs[-1][0], tick)
            else:
                runs.append((tick, tick))
    return runs


@dataclass(frozen=True)
class MotionLimits:
    """Projected speed and acceleration bounds on sampled backward differences."""

    dt: float
    speed: float
    acceleration: float

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.dt, self.speed, self.acceleration)):
            raise ValueError("Use positive finite limits and a positive step")

    def advance(self, velocity: float, steps: int) -> float:
        """Maximum signed displacement, allowing the first acceleration now."""
        if type(steps) is not int or steps < 0 or not isfinite(velocity):
            raise ValueError("Need a nonnegative number of steps and finite velocity")
        if abs(velocity) > self.speed + 1e-10:
            raise ValueError("The measured prefix already violates the speed bound")
        dv = self.acceleration * self.dt
        m = min(steps, max(0, floor((self.speed - velocity) / dv)))
        return self.dt * (m * velocity + dv * m * (m + 1) / 2 + (steps - m) * self.speed)

    def first_exclusion(
        self, positions: Sequence[float], required: Mapping[int, float], *, tolerance=1e-6
    ) -> int | None:
        """First tick ruling out this target on a signed axis, or None.

        required[e] is a necessary minimum coordinate at a possible entry
        tick e. Include EVERY permitted entry tick. positions start at tick 0
        and end before the earliest entry. The caller checks all other contract
        clauses, including prior violations and contact assumptions.
        """
        if not required or len(positions) < 2 or not isfinite(tolerance) or tolerance < 0:
            raise ValueError("Missing entries, insufficient positions or bad tolerance")
        if any(
            type(e) is not int or e < len(positions) or not isfinite(x) for e, x in required.items()
        ) or not all(map(isfinite, positions)):
            raise ValueError("Need finite positions and future entry ticks")
        u = [(b - a) / self.dt for a, b in zip(positions, positions[1:])]
        if any(abs(v) > self.speed + 1e-10 for v in u) or any(
            abs(b - a) > self.acceleration * self.dt + 1e-10 for a, b in zip(u, u[1:])
        ):
            raise ValueError("Prefix violates sampled motion constraints")

        def lost(t):
            return all(
                x - (positions[t] + self.advance(u[t - 1], e - t)) > tolerance
                for e, x in required.items()
            )

        # On a legal prefix every future signed extent is nonincreasing
        # as the decision moves later. This does not apply to pass runs.
        lo, hi = 1, len(positions)
        while lo < hi:
            mid = (lo + hi) // 2
            if lost(mid):
                hi = mid
            else:
                lo = mid + 1
        return None if lo == len(positions) else lo


def handoff_bounds(
    direct: Sequence[bool], alternate: Sequence[bool], breached: Sequence[bool]
) -> tuple[float, float]:
    """Gain interval from a single deployable alternative and irreversible breaches.

    Use paired full-contract grades on the same prefixes. The policy must not
    pick a different controller for each world using hindsight.
    """
    n = len(direct)
    if not n or len(alternate) != n or len(breached) != n:
        raise ValueError("Expected nonempty paired outcomes")
    for d, a, b in zip(direct, alternate, breached):
        if any(type(x) is not bool for x in (d, a, b)) or (b and (d or a)):
            raise ValueError("Invalid grade or completion after an irreversible breach")
    return max(0, sum(alternate) - sum(direct)) / n, (n - sum(breached) - sum(direct)) / n
