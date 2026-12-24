# Experiments

[Back to StreamingRUA](../README.md)

`python scripts/paper_numbers.py` recomputes the numbers of the paper from the records. The scripts below run the simulations again.

## Setup

Fetch and the RoboSuite arms use different MuJoCo versions, so give each its own Python 3.12 environment.

```sh
pip install '.[fetch]'    # Fetch and the lagging actuator, MuJoCo 4.2.0
pip install '.[sim]'      # Panda, UR5e, IIWA, Kinova3 and Jaco, MuJoCo 3.3.7
```

For the Meta-World arm, use a third environment with `pip install metaworld==3.1.2`. Run the scripts from `experiments/streaming`. Results go to `results/streaming`, or to `STREAMINGRUA_OUT`. `WORKERS` sets the number of processes and `LAYOUTS` limits a run to the first layouts:

```sh
cd experiments/streaming
LAYOUTS=16 python fixture.py fetch
```

## Commands

| Paper | Command | Layout seeds |
|---|---|---|
| Section 4, Figure 2 | `python boundary.py run ARM` with `fetch`, `meta`, `panda`, `ur5e`, `iiwa`, `kinova3` or `jaco` | 810000–810063 |
| Section 4 | `python actuator_boundary.py` | 820000–820255 |
| Section 5, Figure 3 | `python fixture.py panda` or `fetch` | 0–511 |
| Section 5 | `python margin_rule.py panda` or `fetch` | 10000–10255 |
| Section 5 | `python messages.py` | 0–511, still and moving |
| Section 5, Figure 4C | `python reserve.py panda` | 730000–730255 |
| Section 6, Figure 4A–B | `python forecast.py predict`, then `evaluate` | 720000–721023 |
| Section 6 | `python camera/live.py qwen05` | 65000–65511 |
| Section 6 | `python push.py calibrate`, `forecast`, `execute` | 20000–21023, 60000–60511 |
| Section 8, Table 14 | `python duplex/replay.py`, `python duplex/replay.py word_end` | 830000–830127 |

### Contact pushing

`push.py calibrate` takes about ten minutes on two cores. The fitted trees vary slightly between scikit-learn versions. `push_42.npz` holds the predictions of the paper.

### Camera and language model

`camera/live.py` renders four markers, fits them from RGB-D and lets a local model read the instruction while the arm keeps moving. Set `GPU_PYTHON` to an interpreter with `torch` and `transformers`, and download `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775` first.

### Full-duplex sessions

```sh
python duplex/speech.py                    # renders the callers with Windows System.Speech
GEMINI_API_KEY=... python duplex/live.py --layouts 4
```

`live.py` opens one Gemini Live Duplex 1 session per controller, streams the caller and the camera, and moves the arm in real time. `pip install '.[fetch,live]'` adds the client.

`python duplex/demo.py` draws the animation of the README from layout 4.

## Figures of the main text

![Success against the margin when the report arrives, for five controllers on Panda and Fetch](../figures/margin.png)

![Success against report delay on an actuator with hidden lag, measured and forecast gain, and the effect of a reserve](../figures/window.png)

The README animation is also available as [MP4](../figures/streamingrua_demo.mp4).

## Records

All files are in [`data/streaming`](../data/streaming). Success rates in the layout tables are weighted by the prior over requests.

| File | One row or entry |
|---|---|
| `boundary_ARM.npz` | `err[layout, commands left − 1, shared commands (2, 4, 6), (one motion, request known from the start), load, request]` is the terminal error in steps, completed at 0.55 or less. Loads run from 0.55 to 1.45. `sep` is the separation, `Q` the authority left, `cap` the measured authority, `n` the direction. |
| `boundary_actuator.npz` | The same for 4, 8, 12 and 16 commands left, completed at 0.08 or less. |
| `probe_ARM.npz` | Response `K` to a single command and zero-command drift, in steps. |
| `margins_ARM.csv` | One outcome: controller, margin when the report arrived, completion, prior. |
| `fixture_ARM.csv` | Success and planning time of ten controller variants on one layout. |
| `margin_rule_ARM.csv` | Success with and without the largest-margin rule, with targets unchanged and after a jump. |
| `metaworld_reach.csv` | Success on Meta-World reach-v3 and the mass of broken promises. |
| `messages.csv` | Success with both messages and with the first one missing. |
| `reserve_panda.csv` | Promised, kept, broken and completed request mass at each reserve. |
| `forecast_outcomes.npz`, `forecast_prediction.csv` | Outcome for each layout, delay and controller, and the forecast made before execution. |
| `camera_qwen05.csv` | One live run: requested marker, reply, reply time, completion. |
| `push_38.npz`, `push_42.npz` | Features, predictions, chosen motion and outcomes on 512 layouts. |
| `duplex_sessions.csv` | One live session: timing of the deciding word, command, speech overlap, last reversible moment, planning time, completion. |
| `duplex_sessions.json` | The caller's words, the model's spoken commands, the ticks at which they took effect and the final position. |
| `duplex_replays.csv` | One replay: command schedule, controller, final distance, completion. |
| `duplex_prediction.csv` | Gain in the last reversible moment predicted before the sessions. |
