"""Evaluate a finite task file without sending it anywhere."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .tree import Scenario, from_successes, optimal_value
from .windows import MotionLimits, common_prefixes, observed_runs


def evaluate(task):
    result = {}
    if "successes" in task:
        paths = task["successes"]
        tree = from_successes(paths, horizon=task.get("horizon"))
        common = common_prefixes(paths)
        result["common_prefix_counts"] = {t: len(v) for t, v in common.items()}
        result["last_full_reveal_tick"] = max(common, default=None)
        result["values"] = {}
        for name, rows in task.get("streams", {}).items():
            if any(row["goal"] not in paths for row in rows):
                raise ValueError("Declare every goal in successes, even an impossible goal")
            stream = [
                Scenario(row["goal"], tuple(row["reports"]), Fraction(str(row.get("weight", 1))))
                for row in rows
            ]
            result["values"][name] = str(optimal_value(tree, stream))
    if "grades" in task:
        result["observed_pass_runs"] = observed_runs(
            {int(t): v for t, v in task["grades"].items()}, step=task.get("step", 1)
        )
    if "motion" in task:
        p = task["motion"]
        limits = MotionLimits(p["dt"], p["speed"], p["acceleration"])
        result["first_exclusions"] = {
            goal: limits.first_exclusion(
                p["positions"],
                {int(t): x for t, x in entries.items()},
                tolerance=p.get("tolerance", 1e-6),
            )
            for goal, entries in p["targets"].items()
        }
    if not result:
        raise ValueError("Provide successes, grades, or motion")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="A local JSON task file")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(json.loads(args.task.read_text(encoding="utf-8"))), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
