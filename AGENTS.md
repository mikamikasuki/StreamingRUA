# AGENTS.md

Guide for AI agents and the people working with them. **Agents are welcome here**: reproduce the paper, plug the controller into your robot, run new experiments, open pull requests.

**StreamingRUA: Physical Choices Are All You Need for Streaming Robot-Use Agents** ([arXiv:2612.37232](https://arxiv.org/abs/2612.37232)) is a theory and a real-time controller for full-duplex streaming robot-use agents: robots that keep moving while an LLM is still thinking, listening or speaking.

## Give this to your agent

Paste one of these into Codex, Claude Code, Cursor or any other coding agent.

**Reproduce**
> Clone https://github.com/mikamikasuki/StreamingRUA, read AGENTS.md, run the checks under "Set up and verify", and report every number that differs from the paper.

**Integrate**
> Read AGENTS.md in https://github.com/mikamikasuki/StreamingRUA. Wrap my existing controller with `filter_command` so that it keeps the likely requests reachable while the model is still answering. Compare failures with and without it on the same seeds.

**Extend**
> Read AGENTS.md in https://github.com/mikamikasuki/StreamingRUA. Pick one question under "Open directions", write down the prediction of the theory first, then run the experiment and compare.

## Core mechanisms

A robot moves before the model has answered. The motion uses up what the robot can still do, so a correct answer can arrive too late. **Physical choices** are the sets of requests that a single policy can still keep achievable. Five results describe how they behave. `z` is a target, `h` its tolerance, `y_t` the arm and `R_t` the reach left.

1. **What an instruction is worth** (Theorem 1). The best guaranteed success depends only on which sets of requests can still be served together. Two situations that leave the same sets open are worth the same, whatever the model, the prompt or the history.
2. **Separation law** (Theorem 2). On independent axes, one policy guarantees every request in a set exactly when both tests hold on every axis:
   * *Motion removes targets:* `|y_t - z_i| <= h_i + R_t`
   * *Time removes pairs:* `|z_i - z_j| <= h_i + h_j + 2 Q_ij`, where `Q_ij` is the smallest reach left over the commands that `i` and `j` share

   Each further shared command of size `b` costs `2b` of separation, however the robot moves.
3. **Last reversible moment** (Theorem 3). `L_i` is the last tick at which the robot can still leave its path and complete request `i`. The best completion probability is the maximum over paths of `sum_i p_i F_i(L_i)`, where `F_i` is the chance that the answer has arrived by then. Mean latency does not appear. What counts is how often the answer beats `L_i`.
4. **Largest margin** (Proposition 1). Among equally good plans, steer to the center of the region that keeps the chosen set alive. This leaves the most room for disturbances on every axis, and any optimizer can adopt it.
5. **Reserve.** Holding back a little reach turns a kept request into a promise that survives moving targets.

The deadline belongs to the robot, not to the model. Keep the clock running while the model thinks: an experiment that pauses the simulator during inference measures a different problem.

## Core findings

| Finding | Evidence |
|---|---|
| One boundary holds across robots | On seven arms, one motion serves both requests in 92.5% of cases below the predicted boundary and 2.4% above it |
| It can be measured on a robot with unknown lag | With hidden lag and backlash, 96.9% below the measured boundary and 3.1% above |
| The margin decides the outcome | Its sign when the report arrives classifies 98.9% of 14,195 Panda outcomes |
| Equal plans are not equal | At the same predicted optimum, 31% fewer failures than rolling MPC on Panda |
| Structure survives lost information | With one of two messages missing, 47% fewer failures than MPC |
| Promises can be bought | A reserve cuts broken promises from 3.28% to 0.28% |
| The value of waiting can be forecast | The gain over pursuit was forecast to peak at a delay of 15 commands and peaked at 14 |
| A correct answer can be worthless | Gemini Live named the right side in all 384 insertions. In real time none succeeded. With eight wall seconds per simulated second, 57 of 64 did |
| Full-duplex gains can be predicted | With Gemini Live Duplex 1, the final request was predicted to stay reachable 0.84 s longer than under pursuit, and stayed 0.78 s longer |

`python scripts/paper_numbers.py` recomputes these results from the records, except the two failure percentages, which follow from its success rates.

## Set up and verify

Python 3.11 or later. No GPU, simulator or API key is needed for this part.

```sh
git clone https://github.com/mikamikasuki/StreamingRUA.git
cd StreamingRUA
pip install '.[paper]' pytest
python examples/streaming.py       # two requests, three policies
python scripts/paper_numbers.py    # recomputes 67 numbers of the paper from the records
python reproduce.py --core         # checksums, tests and offline examples
python -m pytest -q tests
```

Every line of `paper_numbers.py` should start with `ok`. To run the simulations again, follow [docs/experiments.md](docs/experiments.md), which lists the command, seeds and records behind each result.

## Interfaces

Everything below is imported from `streamingrua`.

| Interface | Use it to |
|---|---|
| `StreamingRUA(targets, weights, labels, gain, tol, noise=0)` | Keep requests open while a model answers. Call `.plan(t, history, y)` at every command |
| `filter_command(planner, t, history, y, base, reserve=0)` | Protect the command of an existing policy, VLA or MPC |
| `choose_margin(y, b, remaining, lower, upper, original)` | Choose between equally good plans |
| `Pulse(K, drift, T)` | Account for lag and commands already sent |
| `construct(pos, targets, weights, labels, step, tol)` | Plan the whole branching motion at once |

Conventions that matter:

* `targets` is `(requests, axes)`. `weights` are positive and sum to 1.
* `labels[i, t]` is an integer naming everything heard before command `t` if the request is `i`. Requests that sound the same so far share an ID. Once two histories differ, they never merge again.
* `gain` is how far one full command moves the arm, per tick and axis, in the units of `targets`.
* Commands are normalized to `[-1, 1]`. `y` is the measured position, or `Pulse.project(...)` for an arm with lag.
* `plan` returns `command`, `keep` (requests still protected), `value` (their probability) and `clearance` (margin left).

Protect a controller you already have:

```python
import numpy as np
from streamingrua import StreamingRUA, filter_command

targets = np.array([[-1.8], [1.8]])
labels = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])      # the model answers before command 2
planner = StreamingRUA(targets, [0.6, 0.4], labels, gain=1.0, tol=0.2)

def my_controller(y, goal):                          # your policy, VLA or MPC
    return np.clip(goal - y, -1, 1)

y = np.zeros(1)
for t in range(4):
    heard = labels[1, t]                             # the caller wants request 1
    base = my_controller(y, targets[heard])
    y = y + filter_command(planner, t, heard, y, base).command
print(y)                                             # within 0.2 of 1.8
```

## Start a new experiment

This compares two policies on random layouts when the answer arrives at a chosen tick. Change the layouts, the report time or the policy, and it becomes your experiment.

```python
import numpy as np
from streamingrua import StreamingRUA

T, TOL = 8, 0.3

def failures(policy, report, layouts=256):
    lost = 0.0
    for seed in range(layouts):
        rng = np.random.default_rng(seed)            # same layouts for every policy
        targets = rng.uniform(-5, 5, (3, 2))
        prior = rng.dirichlet(np.ones(3))
        labels = np.array([[0 if t < report else i + 1 for t in range(T)] for i in range(3)])
        for i in range(3):
            agent = StreamingRUA(targets, prior, labels, gain=1.0, tol=TOL)
            y = np.zeros(2)
            for t in range(T):
                if policy == "streamingrua":
                    command = agent.plan(t, labels[i, t], y).command
                else:                                # follow the likeliest request
                    goal = targets[i] if t >= report else targets[prior.argmax()]
                    command = np.clip(goal - y, -1, 1)
                y = y + command
            lost += prior[i] * (abs(y - targets[i]) > TOL + 1e-9).any()
    return 100 * lost / layouts

for report in (2, 4, 6):
    print(report, *(f"{p} {failures(p, report):.1f}%" for p in ("pursue", "streamingrua")))
```

For results that others can compare: fix the seeds, run every policy on the same layouts, weight success by the prior, and give the success rates next to any "fewer failures" percentage.

## Stand on it: how to do research with StreamingRUA

**What you can reuse**

* **A vocabulary:** physical choices, separation law, margin, last reversible moment. They describe any system that acts before the model has finished.
* **A yardstick that outlives models:** compare models by how often their answer beats the last reversible moment, and compare controllers by how far they push that moment back.
* **A baseline:** `StreamingRUA` needs no training and plans a Panda episode in 0.52 ms.
* **Records:** every outcome behind the paper is in [`data/`](data), so many questions can be answered without running a simulator.

**A recipe that works**

1. Measure what the robot can still do: `gain` per command, and lag with `Pulse`.
2. Write down when each request closes and which pairs one motion can serve.
3. Predict the result before running anything: where the boundary lies, which method wins, by how much.
4. Run all methods on the same seeds with the clock running.
5. Compare prediction and outcome. A miss is a finding: it points to something the model of the robot left out.

**Measure the last reversible moment** in your own logs:

```python
import numpy as np
from streamingrua import StreamingRUA

def last_reversible(agent, path, i):
    """Last tick at which request i can still be completed. path[t] is the arm before command t."""
    slack = agent.w[i] + agent.R[:len(path)]
    open_ = (abs(np.asarray(path) - agent.z[i]) <= slack + 1e-9).all(1)
    return int(np.flatnonzero(open_)[-1]) if open_.any() else None

targets = np.array([[-1.8], [1.8]])
labels = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])
agent = StreamingRUA(targets, [0.6, 0.4], labels, gain=1.0, tol=0.2)
pursue = [[0.0], [-1.0], [-1.8], [-1.8]]                 # goes straight for request 0
print(last_reversible(agent, pursue, 1))                 # request 1 closes after this tick
```

An answer that arrives by this tick can still be carried out. One that arrives later cannot.

**Open directions**

| Question | Why it matters | Start from |
|---|---|---|
| How early can a full-duplex model commit to a command? | When the command lands at the end of the deciding word, completion rises to 62.5%. Closing that gap in live sessions is the largest gain on the table | [`experiments/streaming/duplex`](experiments/streaming/duplex) |
| Can a model learn to say the deciding word first? | Post-training on physical value: reward the words that separate requests before they close | `duplex_sessions.json`, `last_reversible` |
| Can a model forecast its own answer? | Better `weights` and report times mean better choices of what to keep open | [`forecast.py`](experiments/streaming/forecast.py) |
| What is the law for coupled limits, obstacles and contact? | Independent axes give an exact test. The coupled case is open ground for theory | [`push.py`](experiments/streaming/push.py), Theorem 2 |
| Does the boundary hold on a physical arm? | Seven simulated arms share one boundary. A real one is the next test | [`boundary.py`](experiments/streaming/boundary.py), `Pulse` |
| How should several robots or people share choices? | One robot's motion can close another's options | `StreamingRUA`, `construct` |
| What else keeps moving while a model decides? | Mobile robots, drones, vehicles, laboratories, power systems: the same two tests, a new `gain` | [`streaming.py`](examples/streaming.py) |

Built something? Open an issue or a pull request and link it. We want to see it.

## Contribute

Fixes, new robots, new models, new baselines and replications are all welcome, including results that disagree with ours.

1. Keep one topic per pull request, and say what changed and why.
2. Add a test in `tests/` for new behavior. Run `python -m pytest -q tests` and `python scripts/paper_numbers.py`.
3. For a new experiment, include the script, the seeds, the raw records and the command that produced them.
4. Leave the released records in `data/` unchanged, and put new ones in new files. `SHA256SUMS` guards the originals.
5. Never commit API keys, tokens or private logs.
6. Commit under the name of the person responsible for the change, without `Co-authored-by` lines for AI tools.

Code is under [MITNC-1.1](LICENSE), data and figures under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Read the license before you redistribute the code.

## Cite

```bibtex
@article{wang2026streamingrua,
  title   = {StreamingRUA: Physical Choices Are All You Need for Streaming Robot-Use Agents},
  author  = {Wang, Ruotong},
  journal = {arXiv preprint arXiv:2612.37232},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.37232}
}
```
