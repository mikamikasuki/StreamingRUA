"""Procedural inspection requests in gripper-relative displacement steps."""
import numpy as np

HORIZON = 8


def _request(kind, seed):
    if kind not in (0, 1) or not 0 <= seed <= 511:
        raise ValueError("kind must be 0 or 1 and seed must be in 0..511")
    rng = np.random.default_rng(np.random.SeedSequence([73129, kind, seed]))
    n = 4 + seed % 4
    groups = 3 if n >= 6 and (seed // 4) % 2 else 2
    membership = np.arange(n) % groups
    rng.shuffle(membership)
    coarse_tick = 2 + (seed // 4) % 2
    exact_tick = 4 + (seed // 8) % 4

    # Candidate endpoint geometry: a rotated array of group centers with
    # individual offsets. Scaling is solely a workspace-coordinate convention.
    angle = rng.uniform(0, 2 * np.pi)
    phase = angle + 2 * np.pi * membership / groups
    centers = np.column_stack((1.9 * np.cos(phase),
                               1.9 * np.sin(phase),
                               0.55 + 0.65 * np.sin(phase + 0.7)))
    centers += rng.uniform([-0.85, -0.85, -0.45], [0.85, 0.85, 0.45])
    centers += rng.uniform([-0.85, -0.85, -0.55], [0.85, 0.85, 0.55], (n, 3))
    centers = np.clip(centers, [-4.3, -4.3, -2.1], [4.3, 4.3, 3.5])

    velocity = np.zeros((n, 3))
    if kind == 1:
        direction = rng.uniform(0, 2 * np.pi)
        velocity[:, 0] = 0.12 * np.cos(direction) + rng.uniform(-0.06, 0.06, n)
        velocity[:, 1] = 0.12 * np.sin(direction) + rng.uniform(-0.06, 0.06, n)
        velocity[:, 2] = rng.uniform(-0.05, 0.05, n)
    # Motion is linear, and endpoints are defined at tick 8.
    initial = centers - HORIZON * velocity
    weights = rng.uniform(0.5, 1.5, n)
    p = weights / weights.sum()
    labels = np.zeros((n, HORIZON), dtype=np.int64)
    labels[:, coarse_tick:exact_tick] = membership[:, None] + 1
    labels[:, exact_tick:] = np.arange(n)[:, None] + groups + 1
    return centers, p, labels, initial, velocity


def generate(kind, seed):
    """Return terminal centers, prior probabilities, and public history IDs."""
    return _request(kind, seed)[:3]


def motion(kind, seed):
    """Return publicly known candidate initial positions and velocities."""
    return _request(kind, seed)[3:]
