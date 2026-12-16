# Panda contact board

Can a simulated Panda keep several terminals reachable as it lowers a spring probe? Each terminal has a physical copy in every bank. The experiment checks whether one common motion can still reach each required row after 1.20 s and each required pad after 1.83 s. The fixture stays fixed throughout a trajectory.

## Run

From the repository root with Python 3.12, install the simulator and test the first placement.

```sh
python -m pip install '.[sim]'
python experiments/board/run.py --smoke
```

The smoke test uses four goals in three banks at a 1 ms step (`k=2, m=1`). Expect 3 opening motions, 6 row motions, 12 successful endpoints, one independent replay and an empty failure list. The minimum seating load is about 0.943 N. The simulator obtains the Panda and table from the installed robosuite package and runs without a display.

For the complete primary experiment use the first command below. The second also runs both numerical refinements. Omit `--workers 4` to run serially.

```sh
python experiments/board/run.py --full --workers 4
python experiments/board/run.py --full --all-steps --workers 4
```

Each step size produces a JSON summary. Failed endpoints include the placement and address in the order `[k, m, bank, row, goal]`. A shared-state or replay mismatch stops verification. The program exits unsuccessfully if any expected endpoint or replay is missing.

## Frozen experiment

[run.py](run.py) samples 48 independent placements with seed 1902873441. Each varies the board center and three pitches. Every placement uses all 15 settings, with 43 first motions, 178 second motions and 708 endpoints. For each order `k` in 2, 3 and 4, there are `k²` goals and `k+1` banks. The first `m` banks share an opening when their internal dividers are lowered from 135 to 61 mm. The separate `m=0` control keeps tall bank dividers and lowers row dividers from 61 to 5 mm.

[probe.py](probe.py) checks the measured bank, row and goal, joint and speed limits, wall clearance, tilt, pad contact and alignment. The tip must sustain at least 0.15 N on one pad throughout the final 100 ms of the 2.45 s trial. Total fixture load cannot exceed 12 N. A placement passes only if every endpoint and shared motion passes.

| Step | Complete placements | Successful endpoints | Minimum seating load | Peak load |
|---|---:|---:|---:|---:|
| 1 ms | 48/48 | 33,984 | 0.940 N | 0.981 N |
| 0.5 ms | 6/6 | 4,248 | 0.941 N | 0.977 N |
| 0.25 ms | 6/6 | 4,248 | 0.941 N | 0.975 N |

The primary criterion requires at least 44 of 48 placements, giving a one-sided exact 95% lower bound above 80%. The observed bound was 93.95%. Both refinements repeat the same first six placements.

## Controller and replay checks

Two development paths exceeded joint speed limits. Before freezing the experiment, the low-row controller extended its final move to 2.24 s. For four rows it stages at a −22 mm offset in y, with a further +9 mm offset in x at bank zero. The offsets are zero for two and three rows.

The original audit found 63 of 90 regenerated trajectories differed in the sign of zero in logged reference coordinates. Numerical values and grades agreed exactly. This replay checks numerical equality of shared references, copies the complete MuJoCo integration state at each split and independently integrates the actual shared command sequence on 30 fixed paths per step size. All 90 reference traces matched byte for byte with that sequence.
