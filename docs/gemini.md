# A live edit during Panda insertion

The demo runs one simulated insertion. At 760 simulated ms a text cue requests the RIGHT correction. The same simulation continues while the client waits. At the next eligible 10 ms control tick it accepts a single LEFT or RIGHT edit. The arm has 2.4 simulated seconds to seat the pin. A separate monitor scores force and seating.

## Test the setup locally

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install '.[sim,live]'
python experiments/insertion/live_demo.py --synthetic-ms 170
```

The local timer returns a fixed direction. It exercises asynchronous dispatch and real MuJoCo integration without calling a model. The simulator can miss a wall-clock deadline on a busy host. Check `max_tick_lag_wall_ms` before interpreting the timing.

## Run one billable session

Check model availability in your Google project and review [pricing](https://ai.google.dev/gemini-api/docs/pricing) and [the robotics streaming interface](https://ai.google.dev/gemini-api/docs/robotics-streaming). The example uses the Gemini Developer API and `gemini-robotics-er-2-streaming-preview`. Preview availability can change.

In Bash, enter the credential at the hidden prompt. It stays out of the command line and the repository.

```bash
(
  read -rsp 'Gemini API key ' GEMINI_API_KEY
  echo
  export GEMINI_API_KEY
  python experiments/insertion/live_demo.py --live --k 1
)
```

Each explicit live run requests one session. No automatic retry or bulk collection is configured by the demo. The key is read from the environment. The example sends only the built-in simulation instruction and a task receipt. Do not commit credentials, raw messages, network traces or service identifiers. Use a project-specific key and rotate any exposed credential.

## Read the result

* `reply_wall_ms` measures wall time from the cue to the parsed tool call. `apply_sim_ms` is the simulation tick that took control. The simulation clock runs at one simulated second per `k` wall seconds. Connection setup occurs before the episode.
* `status` records whether an edit could be dispatched. A missing or invalid edit leaves the original descent running. Exit status 2 indicates no valid dispatch. A valid command can still produce `passed=false`.
* `safe` and `stable` check different parts of the contract. The tool receipt is sent after scoring. Receipt of a command does not certify task completion.

The [adapter](../src/srua/gemini.py) declares a **blocking** simulation tool and sends its result only after the episode. The local physics loop advances independently. The demo uses a single text cue and a direct shift on one fixture. The [384 recorded sessions](../data/live.csv) used a start image and two simulated tool declarations configured as nonblocking. Their measured overlaps describe that run. Google documents blocking operation for physical actions. This demo makes no claim of reproducing those server timings or of controlling physical hardware.

For a new experiment, vary the cue and the control policy independently, retain every assigned trial, log both clocks, and report command receipt, motion change and completion separately. See [the event schema](../experiments/events/README.md).
