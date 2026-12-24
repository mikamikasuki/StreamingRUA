"""Seeded 3-D inspection targets and observation histories.

Coordinates are final gripper offsets from the starting pose. A fixture has
several inspection locations along its length, with nearby adjustment targets
and more distant stations. Reported offsets are fixed per scenario. No targets
are screened for feasibility. Labels identify the information available before
each action; the exact scenario is revealed at the scheduled tick.
"""

import numpy as np


def generate(seed):
    """Return offsets (n, 3), probabilities (n,), and history IDs (n, 8)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 8))

    # A linear fixture with independently varying height and lateral corrections.
    heading = rng.uniform(-np.pi, np.pi)
    along = np.array([np.cos(heading), np.sin(heading)])
    across = np.array([-along[1], along[0]])
    distance = rng.uniform(0.35, 0.95, n)
    far = rng.choice(n, size=max(2, n // 2), replace=False)
    distance[far] = rng.uniform(2.0, 4.2, len(far))
    lateral = rng.uniform(-0.8, 0.8, n)
    xy = distance[:, None] * along + lateral[:, None] * across
    height = rng.uniform(-1.5, 2.5) + rng.normal(0, 0.55, n)
    z = np.column_stack((xy, height))
    z = np.clip(z, [-4, -4, -2], [4, 4, 3])
    p = rng.uniform(0.5, 1.5, n)
    p /= p.sum()

    # Alternate panels receive a coarse report. Split into groups of at least
    # two, then reveal identity. Each half cycles evenly through reveal ticks.
    partial = int(seed) % 2 == 0
    exact_tick = 4 + (int(seed) // 2) % 4
    labels = np.zeros((n, 8), dtype=int)
    group = np.zeros(n, dtype=int)
    if partial:
        order = rng.permutation(n)
        group[order[n // 2:]] = 1
        partial_tick = 2 + (int(seed) // 8) % 2
        labels[:, partial_tick:exact_tick] = group[:, None]
    labels[:, exact_tick:] = np.arange(n)[:, None]
    return z, p, labels
