"""Exact finite-scenario hit-probability MPC with box viability."""
import numpy as np


def choose(y, z, p, labels, b, tol):
    """Return the first normalized control, the maximal attainable hit mass and the chosen set.

    Labels describe observations available before each action. Each coordinate
    evolves independently within the same information tree.
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    p = np.asarray(p, dtype=float)
    labels = np.asarray(labels)
    b = np.asarray(b, dtype=float)
    n, T = labels.shape
    masks = np.arange(1, 1 << n)
    selected = (masks[:, None] & (1 << np.arange(n))) != 0
    masses = selected @ p
    # Each recursion returns pre-action viable boxes for every subset.
    # An inactive node imposes no constraints.
    def visit(rows, t):
        active = selected[:, rows].any(axis=1)
        if t == T - 1:
            use = selected[:, rows, None]
            lo = np.where(use, z[rows][None, :, :] - tol, -np.inf).max(axis=1)
            hi = np.where(use, z[rows][None, :, :] + tol, np.inf).min(axis=1)
            ok = (lo <= hi).all(axis=1)
        else:
            lo = np.full((len(masks), 3), -np.inf)
            hi = np.full((len(masks), 3), np.inf)
            ok = np.ones(len(masks), dtype=bool)
            for group in np.unique(labels[rows, t + 1]):
                child = rows[labels[rows, t + 1] == group]
                cl, ch, co = visit(child, t + 1)
                lo = np.maximum(lo, cl)
                hi = np.minimum(hi, ch)
                ok &= co
            ok &= (lo <= hi).all(axis=1)
        if t == 0:
            # At the root, intersect the post-action box with reachable states.
            return np.maximum(lo, y - b[0]), np.minimum(hi, y + b[0]), ok
        lo = lo - b[t]
        hi = hi + b[t]
        lo[~ok] = np.inf
        hi[~ok] = -np.inf
        return lo, hi, ok

    if T == 0 or n == 0:
        raise ValueError("At least one scenario and one step are required")
    lo, hi, ok = visit(np.arange(n), 0)
    feasible = ok & (lo <= hi).all(axis=1)
    if not feasible.any():
        return np.zeros(3), 0.0, np.zeros(n,bool)
    idx = np.argmax(np.where(feasible, masses, -np.inf))
    post = (lo[idx] + hi[idx]) / 2
    return np.clip((post - y) / b[0], -1, 1), float(masses[idx]), selected[idx]
