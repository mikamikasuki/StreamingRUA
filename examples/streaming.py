"""Two requests, four commands, and a model that answers before the third."""

import numpy as np

from streamingrua import StreamingRUA, filter_command

TARGETS = np.array([[-1.8], [1.8]])
PRIOR = [0.6, 0.4]
HISTORY = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])


def run(request, policy):
    agent = StreamingRUA(TARGETS, PRIOR, HISTORY, gain=1.0, tol=0.2, noise=0.05)
    y = np.zeros(1)
    for t in range(4):
        heard = HISTORY[request, t]
        guess = np.clip(TARGETS[heard] - y, -1, 1)
        if policy == "pursue":
            command = guess
        elif policy == "filter":
            command = filter_command(agent, t, heard, y, guess, reserve=0.05).command
        else:
            command = agent.plan(t, heard, y).command
        y = y + command
    return bool(abs(y[0] - TARGETS[request, 0]) <= 0.2 + 1e-9)


if __name__ == "__main__":
    for policy, label in (("pursue", "Follow the likelier request"), ("filter", "The same, with the filter"),
                          ("preserve", "StreamingRUA")):
        done = [run(i, policy) for i in (0, 1)]
        print(f"{label:30} request A: {'reached' if done[0] else 'missed ':8} request B: {'reached' if done[1] else 'missed'}")
