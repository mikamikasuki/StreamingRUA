# StreamingRUA

<p align="center">
  <a href="https://github.com/mikamikasuki/StreamingRUA/actions/workflows/ci.yml"><img src="https://github.com/mikamikasuki/StreamingRUA/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/mikamikasuki/StreamingRUA/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.25306657"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25306657-blue" alt="DOI"></a>
  <a href="https://github.com/google-deepmind/mujoco"><img src="https://img.shields.io/badge/Sim-MuJoCo%203.3.7-orange" alt="MuJoCo"></a>
</p>


**Robot-use agents are going streaming. Physics decides what their answers are worth.**

Inspired by OpenAI Skydive, where a model operates a simulated robot live through on-screen controls, StreamingRUA studies the next generation of embodied agents: **Streaming Robot-Use Agents (SRUAs)**, in which sensing, model inference and physical motion overlap instead of taking turns. Most LLM robotics work still assumes a stepwise loop: observe, call the model, act. In a streaming loop the arm keeps moving while the model thinks, so a correct answer can arrive after the robot has already lost the option it would have chosen. This repository moves the question from "is the model right?" to "is the model right in time?"

📄 **Paper:** [Just Because You're Too Late: How Physics Shapes the Value of Information in Streaming Robot-Use Agents](https://zenodo.org/records/25306657)

This repository reproduces every result in the paper and lets you apply its method to your own robot or task.

![Streaming vs stepwise robot-use agents and the experimental pipeline](figures/architecture.png)

*System architecture and experimental pipeline. Left: a streaming RUA keeps acting while reports arrive; a stepwise RUA waits for each call. Middle: live sessions with Gemini Live Robotics ER 2 and GPT-6.3 Astra, mapped from wall-clock time to simulated time, with paired actuator-access interventions. Right: MuJoCo insertion and four-parcel catch tasks with physical information deadlines.*

**In progress:** We are building an interactive platform and algorithm for real-time control and task replanning on top of the paper's physical choice tree, reachable-set test R(h) and continuation value J(H_t). When an instruction changes mid-motion, the algorithm optimizes real-time control and task replanning, trading the probability of meeting the new request against the delay it costs. The platform turns the paper's results into a practical application, with release planned for late December 2026.

**What this work establishes**
- **A model of streaming control.** A physical choice tree records which goals a single motion keeps jointly reachable, giving an exact value of information that depends on *when* a report arrives, not only on what it says.
- **Timing can reverse rankings.** Moving one of three parcels flips the ranking of two report streams whose posteriors are identical at every date (2/3 vs 5/9).
- **A tight delay bound.** A one-decision delay costs at most 1 − 2/(1+√n) of optimal success; a simulated Panda attains it for 4, 9 and 16 goals on all 48 held-out placements.
- **Live tests with frontier streaming models.** Prespecified, sealed analyses with real API latency, run on GPT-6.3 Astra and Gemini Live Robotics ER 2.

![Measured text response budgets, distributions of first exclusions, and the effect of waiting ten milliseconds on a four-parcel catch](figures/overview.png)

**A** The line uses 511 recorded final answers. Squares are the two observed clocks. **B** The first physical exclusion bound falls at 33–41 ms during pursuit and 104–114 ms under braking. Bars are per-ms frequencies, normalized within each row. The gold row starts at the later scanner reveal. **C** On 320 independent layouts the robot knows the correction at 80 ms. Switching at 90 ms avoids a neighboring parcel more often. Disabling bracket contact removes most of the gain. Whiskers show paired-layout bootstrap 95% intervals for each rate. [Rebuild this figure](scripts/overview.py) · [Interpret the measurements](docs/evidence.md)

## Try it offline

Python 3.11 or newer runs the core with the standard library alone. No account or model key is needed.

```sh
git clone https://github.com/mikamikasuki/StreamingRUA.git
cd StreamingRUA
python3 reproduce.py --core
```

This checks the input hashes, solves the example trees with exact rational arithmetic, recomputes exclusion times from measured trajectories and tests the event evaluator.

GitHub Actions runs the offline core and pytest regression suites on Python 3.11 and 3.12 for pushes to `main` and pull requests. The core runs before installing optional dependencies; pytest also checks the Gemini adapter using mocked sessions. No model credentials, live API requests or simulator are needed. Full simulation sweeps and live API experiments are outside CI.

For the statistical analysis, figures and three headless MuJoCo experiments, use Python 3.12. The following commands use a POSIX shell.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[paper,sim]'
python reproduce.py --sim
```

The last command runs the offline analysis and one fixture per task. It writes the overview, the half-column decision-window plot and per-millisecond frequencies to `results/`. Use `python reproduce.py` with `.[paper]` for the analysis alone. The larger simulation sweeps are separate commands below.

## Bring your own task

The tree solver takes a list of successful action sequences for each goal. An action can be a controller, a tool call or a trajectory segment. Give equal names only to genuinely shared actions. Each decision uses the report history available at that date.

```python
from srua.tree import Scenario, from_successes, optimal_value
from srua.windows import common_prefixes

successes = {
    "left":  [("approach", "turn left")],
    "right": [("approach", "turn right")],
}
tree = from_successes(successes)
late = [Scenario(goal, (None, goal)) for goal in successes]

print(optimal_value(tree, late))       # 1
print(max(common_prefixes(successes))) # 1, just before the second action
```

Replace the shared approach with two different first moves and the best score with that late report falls to 1/2 under a uniform prior. Try `python -m srua examples/task.json` after installation. The [input guide](docs/windows.md) explains how to use measured outcomes and motion limits as well as successful paths.

| Research question | Tool | What you get |
|---|---|---|
| What options does a motion preserve? | [`from_successes`, `reduce_tree`](src/srua/tree.py) | A physical choice tree with dominated alternatives removed |
| Can one design match another for every exogenous report law? | [`dominates`, `comparison_stream`](docs/trees.md) | A recursive comparison and a finite test stream |
| How much is an earlier observation worth? | [`optimal_value`](examples/forecast.py) | The best causal score at each information schedule |
| When does a correction stop working? | [`observed_runs`, `MotionLimits.first_exclusion`](docs/windows.md) | Tested pass runs and a separate physical exclusion bound |
| Could a better controller still help? | [`handoff_bounds`](src/srua/windows.py) | Lower and upper gains using a demonstrated recovery and past violations |
| Did the reply actually change the motion? | [Event evaluator](experiments/events/) | Linked reply, dispatch, motor, motion and task events on two clocks |

The exact tree comparison assumes a common finite decision calendar, public deterministic dynamics and exogenous reports. A sampled menu supplies witnesses. Certifying a physical limit requires exhaustive coverage or an independent exclusion. [Assumptions and examples](docs/trees.md)

## Reproduce the findings

| Experiment | Command from the repository root | Reference result |
|---|---|---|
| Three parcels | `python examples/reversal.py` | Moving the middle parcel reverses the preferred stream, 5/9 versus 2/3 |
| Forecast timing | `python examples/forecast.py` | One decision of delay costs 1/3, 1/2 and 3/5 for 4, 9 and 16 goals with high dividers |
| Physical exclusion | `python scripts/closure.py` | First exclusion medians of 36.5 ms in pursuit and 109 ms under braking |
| Text updates | `python scripts/analyze.py` | In the primary condition braking gains 40.23 points on reversals and costs 9.38 on confirmations |
| Recorded Gemini Live | `python experiments/events/measured.py` | 384 correct directions, 313 dispatches and 308 motion changes before the boundary |
| [Panda interception](experiments/interception/) | `python experiments/interception/run.py --full --workers 4` | 10,240 trajectories at 1 ms. Intact completion rises from 911/2560 to 1227/2560 |
| [Panda contact board](experiments/board/) | `python experiments/board/run.py --full --workers 4` | 48 placements, 15 divider settings and 708 endpoint witnesses per placement |
| [Panda insertion](experiments/insertion/) | `python experiments/insertion/replay.py --all > panel.jsonl` | 103/192 completions under continued descent and 192/192 under a protected wait. Verify with `python experiments/insertion/check_panel.py panel.jsonl` |

Use `--all-steps` with the board or interception command to include numerical refinements. On the separate three-parcel task the count of fully witnessed pairs fell from 298/320 to 262/320 on the finest grid. The [study guide](docs/evidence.md) lists the denominators, units, unresolved failures and the distinction between a service measurement, a replay and a new simulation. [Protocol records](protocols/) · [Data tables](data/) · [Integrity checks](SHA256SUMS)

## Connect Gemini Live

The [live demo](docs/gemini.md) sends one explicit side correction to a simulated Panda. Start with a local timer. Only `--live` requests a billable session.

```sh
python -m pip install '.[sim,live]'
python experiments/insertion/live_demo.py --synthetic-ms 170
```

With a project key supplied through `GEMINI_API_KEY`, run `python experiments/insertion/live_demo.py --live --k 1`. The simulator keeps advancing during inference. Inspect the arrival time, takeover tick, force limit and final seating independently. The historical two-receiver experiment and this single-tool example use different interfaces. [Setup and scope](docs/gemini.md)

## Reuse and attribution

Cite the [software record](CITATION.cff) and identify the Git commit used for your experiment. When reporting a window, include its clock origin, action menu, contract, and whether the endpoint is observed or certified.

Code and documentation are licensed under [Apache-2.0](LICENSE). Original data and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution. MuJoCo and robosuite supply robot assets at runtime.
