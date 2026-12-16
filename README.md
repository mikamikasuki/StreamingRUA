# StreamingRUA

**When a robot receives a correction, which actions can it still take?**

A moving arm may hear the right answer after it has lost the ability to act on it. Even an early answer can cause trouble if the controller must switch immediately. StreamingRUA provides tools to measure both effects in Streaming Robot-Use Agents (SRUAs), where model inference, new observations and physical execution overlap.

Research software for *Just Because You’re Too Late: How Physics Shapes the Value of Information in Streaming Robot-Use Agents*.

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
