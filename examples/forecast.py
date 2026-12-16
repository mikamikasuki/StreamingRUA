"""Jointly check the contact menus, the causal solver and the forecast-delay bound."""

import csv
from fractions import Fraction
from pathlib import Path

from srua.tree import Scenario, choice, leaf, optimal_value


def partitions(q):
    """Directions of the affine plane over F2, F3 or F4."""
    if q not in (2, 3, 4):
        raise ValueError("The contact fixtures have orders 2, 3, and 4")
    for slope in range(q + 1):
        lines = [[] for _ in range(q)]
        for x in range(q):
            for y in range(q):
                if slope == q:
                    label = x
                elif q == 4:
                    # GF(4) encoded by two bits modulo u^2 + u + 1.
                    product = (x if slope & 1 else 0) ^ (x << 1 if slope & 2 else 0)
                    label = y ^ (product ^ 7 if product & 4 else product)
                else:
                    label = (y - slope * x) % q
                lines[label].append((x, y))
        yield lines


def values(q, m):
    lines = list(partitions(q))
    # A lowered divider lets one common motion keep m neighboring banks.
    # m = 0 is the separate control with free movement across rows in each bank.
    if m == 0:
        return Fraction(1), Fraction(1)
    options = [lines[:m]] + [[direction] for direction in lines[m:]]
    tree = choice(
        *(
            choice(*(choice(*(leaf(z) for z in row)) for direction in banks for row in direction))
            for banks in options
        )
    )

    def reports(early):
        for h, direction in enumerate(lines):
            for j, row in enumerate(direction):
                for goal in row:
                    yield Scenario(goal, (h if early else None, (h, j), goal))

    return optimal_value(tree, reports(True)), optimal_value(tree, reports(False))


def main():
    table = Path(__file__).resolve().parents[1] / "data" / "board.csv"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    for q in (2, 3, 4):
        for m in range(q + 2):
            v, u = values(q, m)
            predicted = Fraction(q * m + q + 1 - m, q * (q + 1)) if m else Fraction(1)
            if v != 1 or u != predicted:
                raise ValueError("Forecast formula disagrees with causal solver")
            cells = [r for r in rows if (int(r["k"]), int(r["m"])) == (q, m)]
            if len(cells) != 60:
                raise ValueError("Expected 48 primary and two six-layout refined panels")
            for r in cells:
                for label, score in [("123", v), ("223", u)]:
                    hits = score * q * q * (q + 1)
                    if int(r["lo" + label]) != hits or int(r["hi" + label]) != hits:
                        raise ValueError(f"Certificate mismatch at layout {r['i']}")
            print(f"Goals {q * q:2}   m={m}   early {v}   late {u}   loss {v - u}")


if __name__ == "__main__":
    main()
