"""Three parcels and two streams with matched posterior laws at each date."""

from fractions import Fraction

from srua.tree import Choice, Scenario, choice, leaf, optimal_value


def layout(isolated: str) -> Choice:
    """Commit to one parcel now or choose between the other two later."""
    if isolated not in ("L", "R"):
        raise ValueError("the isolated parcel must be L or R")
    other = "R" if isolated == "L" else "L"
    return choice(choice(leaf(isolated)), choice(leaf("C"), leaf(other)))


def stream(name: str) -> tuple[Scenario, ...]:
    """Nine equally likely cases. Labels at the two dates are public."""
    if name not in ("A", "B"):
        raise ValueError("the stream must be A or B")
    rows = [Scenario("C", ("center", "C"))]
    for heavy in ("L", "R"):
        # Four cases give the heavy parcel half the conditional mass.
        # The other service leaves a uniform triple and reveals the extra copy.
        reveal_all = heavy == ("L" if name == "A" else "R")
        for z in ("L", "C", "R"):
            rows.append(Scenario(z, (heavy, z if reveal_all else "unknown")))
        rows.append(Scenario(heavy, (heavy, heavy)))
    return tuple(rows)


def main() -> None:
    interaction = Fraction()
    for side in ("L", "R"):
        tree = layout(side)
        a, b = (optimal_value(tree, stream(name)) for name in ("A", "B"))
        print(f"{side} isolated   A = {a}   B = {b}")
        interaction += b - a if side == "L" else a - b
    print(f"Change in B's advantage = {interaction}")


if __name__ == "__main__":
    main()
