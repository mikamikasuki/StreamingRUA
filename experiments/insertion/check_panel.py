"""Check ordered regenerated trajectory hashes and counts from replay.py --all."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

PANEL = "eff0b03506668cc1ee6d89184697461707a39a737a6e6241f4455762cb1f0352"


def check(source):
    rows = [json.loads(line) for line in source if line.strip()]
    if len(rows) != 193:
        raise ValueError("Expected 192 paired worlds followed by a count summary")
    digest = hashlib.sha256()
    counts = {"continue": 0, "hold": 0}
    for (layout, sign), r in zip(product(range(1800, 1896), (-1, 1)), rows[:-1]):
        if (r["layout"], r["sign"]) != (layout, sign):
            raise ValueError("Missing or out-of-order world")
        for mode in counts:
            digest.update(bytes.fromhex(r[mode]["trace_sha256"]))
            counts[mode] += int(r[mode]["passed"])
    if counts != {"continue": 103, "hold": 192} or rows[-1] != {
        "paired_worlds": 192,
        "passes": counts,
    }:
        raise ValueError(f"Unexpected counts {counts}")
    print("Panel counts match", counts)
    if digest.hexdigest() != PANEL:
        raise ValueError(
            "Trajectory digest differs. Compare numerical outputs and runtime versions."
        )
    print("All 384 trajectory digests match the reference panel.")


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        check(f)
