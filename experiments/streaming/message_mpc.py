"""Causal scenario-tree terminal-box MPC for the integrator surrogate.

Each time/observation-history pair has one bounded three-axis command. The
objective is expected squared terminal distance to the tolerance box plus a
small expected command-energy penalty. Future commands may branch only when
the provided observable history labels differ. A probability-preconditioned
accelerated projected gradient method solves the convex problem online.
"""
import numpy as np


def choose(pos, targets, weights, labels, t, step, tol):
    """Return the first normalized command of the scenario-tree plan."""
    pos = np.asarray(pos, dtype=float)
    targets = np.asarray(targets, dtype=float)
    weights = np.asarray(weights, dtype=float)
    labels = np.asarray(labels)
    horizon = labels.shape[1] - int(t)
    if horizon <= 0 or step <= 0:
        return np.zeros(3)
    weights = weights / weights.sum()
    n = len(weights)
    # Separate nodes at each time even if their numeric labels coincide.
    indices = []
    offset = 0
    for k in range(int(t), labels.shape[1]):
        _, inv = np.unique(labels[:, k], return_inverse=True)
        indices.append(inv + offset)
        offset += int(inv.max()) + 1
    indices = np.asarray(indices).T
    path = np.zeros((n, offset))
    path[np.arange(n)[:, None], indices] = 1.0
    mass = weights @ path
    invmass = 1.0 / np.maximum(mass, 1e-15)
    # Work in units of one command displacement. The Hessian norm in the
    # probability-weighted node metric is bounded by horizon + penalty.
    goal = (targets - pos) / step
    radius = float(tol) / step
    penalty = 0.002
    u = np.tile(np.clip((weights @ goal) / horizon, -1., 1.), (offset, 1))
    y = u.copy()
    momentum = 1.0
    for _ in range(80):
        error = path @ y - goal
        residual = error - np.clip(error, -radius, radius)
        gradient = (path.T @ (weights[:, None] * residual)) * invmass[:, None]
        gradient += penalty * y
        new = np.clip(y - gradient / (horizon + penalty), -1., 1.)
        next_momentum = (1. + np.sqrt(1. + 4. * momentum * momentum)) / 2.
        y = new + ((momentum - 1.) / next_momentum) * (new - u)
        u = new
        momentum = next_momentum
    return u[indices[0, 0]].copy()
