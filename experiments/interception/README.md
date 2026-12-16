# Catching a falling parcel after a reversal

A simulated Panda starts moving toward one pair of falling parcels at 40 ms. At 80 ms it receives the correct instruction to reverse. Should it switch immediately or keep moving for another 10 ms? This experiment compares both choices on the same layouts. A second intervention turns off collisions with the cup bracket while preserving its mass, inertia and reference trajectory.

## Run the experiment

From the repository root, install the simulation dependencies in a Python 3.12 environment.

```sh
python -m pip install '.[sim]'
python experiments/interception/run.py --smoke
```

The smoke test runs 32 MuJoCo trajectories on the first layout at a 1 ms integration step. It checks the shared histories and compares the measured counts with the reference results. The program builds the Panda and table from the installed robosuite assets and runs on CPU without a display.

| Switch | Catches with bracket contact | Catches with contact disabled | Neighbor hits on active branches |
|---|---:|---:|---:|
| 80 ms | 3/8 | 4/8 | 1/4 |
| 90 ms | 4/8 | 4/8 | 0/4 |

Use the first command below for all 320 layouts at the primary step. The second runs the same panel at 1, 0.5 and 0.25 ms, retaining the original millisecond controller updates. Choose either command. Omit `--workers 4` to use one process.

```sh
python experiments/interception/run.py --full --workers 4
python experiments/interception/run.py --full --all-steps --workers 4
```

Each integration step size produces one JSON summary on standard output. The program exits with an error if the completion counts, neighbor-contact counts or classification errors differ from the reference. Platform and solver differences can affect near-boundary contacts. The tested direct dependencies are NumPy 2.3.5, SciPy 1.17.0, MuJoCo 3.3.7 and robosuite 1.5.1.

## What changes between branches

Each layout has two starting directions. The scanner at 368 ms distinguishes the members of the newly requested pair. For a target in the other pair the receiver uses a common guess until exact identity arrives at 460 ms. All four targets have equal weight. Each trajectory runs to 820 ms and must satisfy the full contact, entry, arm motion and final 100 ms retention checks in [panda.py](panda.py).

[run.py](run.py) checks that branches sharing an observation history have identical sampled states through the relevant decision. The geometric check bounds how far two mouths starting from the same position and velocity can separate. It rules out preserving targets from different groups after 368 ms and any two targets after 460 ms. Each collision intervention uses the same commands as its intact counterpart. The trajectories must agree up to first bracket contact and throughout if no bracket contact occurs.

The collision forecast uses the nominal translating bracket box and the free flight of the other parcel in the same pair. It predicts contact when their minimum signed clearance is nonpositive. The timing rule evaluates both possible active members before the scan and chooses 90 ms only if the worst clearance at 80 ms is nonpositive and improves at 90 ms. Its decision cannot depend on which member will be requested.

## Reference results

At 1 ms, the complete panel has 10,240 trajectories. Each score uses 320 layouts × 2 directions × 4 targets. The collision forecast uses only the two active members under intact dynamics, giving 1,280 branches at each switch.

| Switch | Intact completion | Contact disabled | Neighbor hits |
|---|---:|---:|---:|
| 80 ms | 911/2560 | 1223/2560 | 316/1280 |
| 90 ms | 1227/2560 | 1261/2560 | 34/1280 |

Waiting 10 ms gained 12.34 percentage points with the intact cup and 1.48 with bracket collisions disabled. The difference was 10.86 points (95% paired interval 9.65–12.07). The disabled condition isolates a contribution of bracket contact. Only the intact condition tests the original apparatus.

The geometric forecast identified all 350 neighbor contacts without false alarms in the primary panel. Other failures still occurred. The timing rule completed 47.19%, compared with 47.93% for always switching at 90 ms.

The full run reports effects as probability differences. It resamples whole layouts 20,000 times with seed 91580431, keeping all paired branches together. The joint test requires positive one-sided 95% lower limits for both the intact gain and its difference from the contact-disabled gain. The primary step is 1 ms. Finer steps check numerical sensitivity on the same layouts generated from seed 786443691.
