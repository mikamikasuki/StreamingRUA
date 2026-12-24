<h1 align="center">StreamingRUA</h1>
<p align="center"><b>Physical Choices Are All You Need for Streaming Robot-Use Agents</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.37232"><img src="https://img.shields.io/badge/arXiv-2612.37232-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2612.37232"></a>
  <a href="https://arxiv.org/pdf/2612.37232"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper PDF"></a>
  <a href="https://github.com/mikamikasuki/StreamingRUA/actions/workflows/ci.yml"><img src="https://github.com/mikamikasuki/StreamingRUA/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f" alt="License Apache 2.0"></a>
</p>

<p align="center">
  <img src="figures/streamingrua_demo.gif" width="860" alt="Two simulated Fetch arms hear Head for Alpha and then Switch to Charlie. The arm that follows the latest command can no longer reach Charlie before the correction is spoken and misses by 16 cm. StreamingRUA keeps Charlie in reach and gets there.">
</p>

<p align="center"><i>Both arms get the same words at the same moment. The left arm lost Charlie at 3.0 s, before the operator asked for it at 3.8 s.</i></p>

A large language model needs time to answer, and a robot keeps moving while it waits. The answer can be right and still useless, because the motion has already used up the robot's ability to carry it out.

**StreamingRUA** is a theory and a controller for **streaming robot-use agents**: robots that move while an LLM is still thinking, listening or speaking. At every command it computes which requests one motion can still serve, keeps the most probable set, and leaves the widest margin for the answer to come. It works with any model, needs no training, and plans a Panda episode in 0.52 ms.

## Results

| | Baseline | StreamingRUA |
|---|---:|---:|
| Spoken correction, replayed with the command at the end of the deciding word, against following the latest command | 37.5% | **62.5%** |
| Live camera and Qwen2.5-0.5B, 512 late instructions, against immediate pursuit | 126 | **318** |
| One of two messages goes missing, against MPC | 81.08% | **89.93%** |
| Same predicted optimum on Panda, against exhaustive rolling MPC | 91.18% | **93.92%** |
| Contact pushing, correction at tick 42 of 50, against timing alone | 74.41% | **83.34%** |

* **One law, seven arms.** On Fetch, Sawyer, Panda, UR5e, IIWA, Kinova3 and Jaco, one motion serves two requests in 92.5% of cases on one side of the predicted boundary and in 2.4% on the other.
* **Margin decides the outcome.** Its sign when the report arrives classifies 98.9% of 14,195 outcomes across five controllers.
* **0.78 s more to change your mind.** With Gemini Live Duplex 1, the final request stays reachable 0.78 s longer than when following the latest command, with an eighth of the planning time of MPC.
* **A correct answer can be worthless.** Gemini Live named the right side in all 384 insertions. In real time none succeeded. With eight wall seconds per simulated second, 57 of 64 did.

![Seven robot arms collapse onto one boundary when request separation is divided by the separation law](figures/boundary.png)

## How it works

![StreamingRUA overview: turn-based and streaming agents, what a motion leaves open, the two ways of losing a choice, and the control loop](figures/streaming_overview.png)

A robot's **physical choices** are the sets of requests that a single policy can still keep achievable. They shrink in two ways.

1. **Time removes pairs.** Every command shared before a report makes more pairs of requests incompatible, whatever the robot does. A pair survives while $|z_i-z_j|\le h_i+h_j+2Q_{ij}$ on every axis.
2. **Motion removes targets.** A single request survives while $|y_t-z_i|\le h_i+R_t$.

Here $z$ is a target, $h$ its tolerance, $y_t$ the arm, $R_t$ the reach left and $Q_{ij}$ the reach left after the reports that tell the two requests apart. For independently bounded axes the two tests are exact. The controller keeps the most probable set that passes both and steers to the center of the region that preserves it.

## Quick start

```sh
git clone https://github.com/mikamikasuki/StreamingRUA.git
cd StreamingRUA
pip install .
python examples/streaming.py
```

```python
import numpy as np
from streamingrua import StreamingRUA

targets = np.array([[-1.8], [1.8]])         # two requests, in command steps
prior   = [0.6, 0.4]
history = np.array([[0, 0, 0, 0],           # what the robot has heard before each command:
                    [0, 0, 1, 1]])          # the model names the request before command 2

agent = StreamingRUA(targets, prior, history, gain=1.0, tol=0.2)
y = np.zeros(1)                             # measured position
for t in range(4):
    decision = agent.plan(t, history[1, t], y)
    y = y + decision.command                # send to your robot
    print(t, decision.keep, y)
```

The robot stays between the two targets while the model decides, then reaches the one it names. Going straight for the likelier target fails here.

**Already have a controller?** [`filter_command`](src/streamingrua/plugin.py) changes its command only when that command would lose a request worth keeping. **Slow or lagging arm?** Measure its response to single commands and pass it to [`Pulse`](src/streamingrua/pulse.py). On the Panda this raised success from 65.86% to 93.92%.

| You want to | Use |
|---|---|
| Keep requests open while a model answers | [`StreamingRUA`](src/streamingrua/components.py) |
| Protect an existing policy, VLA or MPC | [`filter_command`](src/streamingrua/plugin.py) |
| Choose between equally good plans | [`choose_margin`](src/streamingrua/margin.py) |
| Account for lag and commands already sent | [`Pulse`](src/streamingrua/pulse.py) |
| Plan the whole branching motion at once | [`construct`](src/streamingrua/box.py) |

## Reproduce the paper

```sh
pip install '.[paper]'
python scripts/paper_numbers.py
```

This recomputes 67 numbers of the paper from the released records in a few seconds. To run the simulations again, see the [experiment guide](docs/experiments.md).

| Experiment | Code | Records |
|---|---|---|
| Boundary on seven arms and a lagging actuator | [`boundary.py`](experiments/streaming/boundary.py), [`actuator_boundary.py`](experiments/streaming/actuator_boundary.py) | `boundary_*.npz` |
| Five controllers and the margin | [`fixture.py`](experiments/streaming/fixture.py) | `fixture_*.csv`, `margins_*.csv` |
| Largest-margin rule inside MPC | [`margin_rule.py`](experiments/streaming/margin_rule.py) | `margin_rule_*.csv` |
| A missing message | [`messages.py`](experiments/streaming/messages.py) | `messages.csv` |
| The price of a kept promise | [`reserve.py`](experiments/streaming/reserve.py) | `reserve_panda.csv` |
| Forecasting when to stay uncommitted | [`forecast.py`](experiments/streaming/forecast.py) | `forecast_*` |
| Camera and language model in the loop | [`camera/`](experiments/streaming/camera) | `camera_qwen05.csv` |
| FetchPush under contact | [`push.py`](experiments/streaming/push.py) | `push_*.npz` |
| Gemini Live Duplex 1 | [`duplex/`](experiments/streaming/duplex) | `duplex_*` |
| Insertion with Gemini Live | [`insertion/`](experiments/insertion) | [`live.csv`](data/live.csv) |
| Catching, turning 10 ms later | [`interception/`](experiments/interception) | [`switch.csv`](data/switch.csv) |

Records are in [`data/streaming/`](data/streaming), one row per layout, session or outcome.

## Questions

**What is a streaming robot-use agent?** A robot-use agent (RUA) is an LLM that operates a robot. It is streaming when the arm moves while information is still arriving and that information can still change the motion under way. An agent that only sends out its plan piece by piece streams its output.

**How do I handle LLM latency in robot control?** Ask when each request stops being reachable, not how long the model takes on average. The *last reversible moment* of a request is the deadline a model has to meet. A faster model helps only if its answer more often arrives before it, and a better motion moves it back.

**Does it replace my VLA or MPC?** It sits on top. Any planner that finds several equally good plans can adopt the margin rule. Added to rolling MPC, it gained 2.68 points on Panda and 1.74 on Fetch when the targets jumped.

**Which models does it work with?** Any model that names a request, in text or speech. The paper uses Gemini Live, Gemini Live Duplex 1, GPT-6.3 Astra, Qwen2.5, OLMo 2 and SmolLM2.

## Also in this repository

[**Just Because You're Too Late**](docs/too_late.md): how physics shapes the value of information in streaming robot-use agents ([Zenodo](https://zenodo.org/records/25306657)). It adds exact physical choice trees, a tight bound on what a late forecast costs, and the Panda insertion, catching and contact-board experiments, in the `srua` package.

## Citation

```bibtex
@article{wang2026streamingrua,
  title   = {StreamingRUA: Physical Choices Are All You Need for Streaming Robot-Use Agents},
  author  = {Wang, Ruotong},
  journal = {arXiv preprint arXiv:2612.37232},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.37232}
}
```

Code is under [Apache-2.0](LICENSE). Data and figures are under [CC BY 4.0](LICENSES/CC-BY-4.0.txt).

<sub>Keywords: streaming robot-use agents, LLM robot control, real-time robot control, language model latency, full-duplex language models, embodied AI, physical AI, reachability, model predictive control, human-robot interaction, MuJoCo, Gemini Live</sub>
