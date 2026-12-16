# Panda insertion with a late directional command

Run a paired 3D MuJoCo experiment on a compliant guide. A square pin is rigidly attached to the Panda end effector. Both branches start from the same dynamic state at 1.04 s. **HOLD** maintains the vertical target at −40 mm while physics continues. **CONTINUE** follows the original descent to −49 mm. At 1.22 s the controller receives the same correct lateral direction on both branches. A common velocity-feedback program then unloads and inserts the pin. The task ends at 2.40 s. This measures preparation while waiting for authoritative direction under a controlled delivery clock.

## First run

With `uv` and network access to install dependencies, run the following from the package directory on macOS or Linux.

```sh
sh run_clean.sh
```

The script creates a temporary Python 3.12 environment, installs the four pinned packages and their dependencies, checks installation compatibility, runs the first paired simulation and removes the environment. The simulation uses CPU physics with rendering disabled. The tested platform was macOS arm64 with CPython 3.12.15. The fresh installation used about 0.9 GB plus the package cache. No camera, robot or language service is required.

For a persistent environment and the full panel, use Python 3.12 with pip.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python test_replay.py
python replay.py --save pair.npz
python replay.py --all > panel.jsonl
python check_panel.py panel.jsonl
```

Use a new filename with `--save`. Keep stderr separate from the JSON stream. The stock robosuite logger may report missing optional robot models, personal macro overrides or an unused whole-body IK controller. This example uses the built-in Panda, default configuration and its own tip inverse kinematics.

## Expected results

The first world is layout 1800, guide sign −1 and correction +6 mm. The change in target occurs after 520 integration steps. The controller receives the direction after 610 steps. Both paths include the full 1,200 samples at 2 ms spacing.

| Branch | Peak normal force | Stable seat | Full contract |
|---|---:|---|---|
| CONTINUE | 96.072109 N | Yes | Fail |
| HOLD | 28.954892 N | Yes | Pass |

The full panel covers 96 placements drawn in seed order from 602311 and both guide mirrors. Expected counts are 103/192 for CONTINUE and 192/192 for HOLD. The 192 paired worlds share 96 independently drawn placements. These are the primary two branches of the experiment at one integration step and one intervention time.

The contract checks total fixture normal load ≤50 N and non-pin fixture contact ≤0.1 N on every step. During the final 150 ms the seat load must stay ≥0.5 N and tip depth ≥47 mm. Each tip coordinate must have peak-to-peak range below 0.6 mm. The template scene comes from the installed robosuite package. The script removes the Door object before compiling the insertion assembly and adds the custom pin, seat, walls and compliant guide.

## Verification

`test_replay.py` checks prefix equality, timing, changes in measured tip position during HOLD, slew limits and the monitor. Archived first-world summary measurements in `reference.json` use absolute tolerance 10⁻⁶ in the listed units. Bitwise comparison is also reported. Cross-platform numerical differences can change contact histories. A mismatch warrants comparing the numeric traces and controller grades.

`check_panel.py` checks the counts, world ordering and a single aggregate digest computed from the original 384 trajectory fingerprints. Each fingerprint hashes the full C-order array as little-endian float64 using SHA-256. The aggregate hashes the concatenated 32-byte fingerprints in layout order, signs −1 then +1, CONTINUE then HOLD. This check is intentionally stricter than comparing grades.

The optional NPZ contains arrays named `continue` and `hold`. Zero-based columns are 0 elapsed seconds, 1–2 target x and z in mm, 3–5 tip xyz in mm, 6–8 summed fixture, seat and other load in N, 9 guide axial deflection in mm, 10–15 wrist force and torque, 16–22 arm commands and 23–29 joint positions. Time is logged after stepping. Targets and tip positions are taken at the start of that step.
