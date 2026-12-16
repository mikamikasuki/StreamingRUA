# Evidence guide

All physical results here use MuJoCo. The service studies coupled actual API or text requests to simulation. A timing table can reproduce an analysis of that run. Calling the service again samples a different execution.

## What one row represents

| File under [data](../data/) | Unit and fields |
|---|---|
| `triplets.csv` | One reflected layout pair at one integration step. `i` indexes the pair, `tau` is nominal flight time in ms, `us` is the step in microseconds. `n` counts successful witnesses out of 12. `cert` marks complete paired certification, `left` and `right` the individual layouts. |
| `board.csv` | One layout, step, field order `k` and divider setting `m`. The two digits after the first in each schedule code identify the dates of the line and exact identity. The first digit is the status date. Lower and upper success counts use denominator $k^2(k+1)$. `m=0` is the low-row control. |
| `updates.csv` | One of 512 text assignments. `n` joins the outcome and prefix tables. `idx` is the layout, `template` the resampling stratum, `arm` the service policy, `k` the clock ratio, `a` the initial side, `b` the reversal flag and `j` the active scanner. Left is 0. `draft_tick` and `final_tick` use simulation ms from reset and −1 for absent. Interpret correctness flags only for available outputs. `delay_ms` is the wall delay after the amendment, empty for the missing answer. `side0/1` are replay scores of locking a side at 160 ms. `cut_*` are absolute first exclusions. `scan_ms` starts at 368 ms. |
| `outcomes.csv` | One of four potential target grades for a receiver and assignment. `ok` is binary full-contract completion. Six receivers per call give 12,288 grades. |
| `positions.csv`, `goals.csv`, `links.csv` | The 427 distinct sampled prefixes, 128 target geometries and 2,048 links between trials and prefixes. `x0` through `x368` are measured receiver coordinates relative to the nominal center in metres at 1 ms resolution with the final withheld. `side` is opposite the incumbent. Goals give landing coordinates at `tau` seconds, planar velocities (m/s) and cup half-width (m). |
| `transfer.csv` | One of 5,580 fixed-controller tests. `t` is the switch tick, `own_c` the opening's first exclusion. `ok0` through `ok3` are target grades. `both` means catches on both active branches. `score` averages all four. The regular 2 ms sweep has additional local probes near exclusion. |
| `switch.csv`, `margins.csv` | Fresh paired layouts, 30,720 grades and 960 separation checks. Step is $1/m$ ms. `a` is initial side, `j` its opposite, `release` the transfer tick, `off` disables bracket collisions. `gap_mm` is minimum nominal clearance, `hit` the measured neighbor contact. Evaluate classification on `active=1, off=0`. `cross` and `pair` are minimum required separation margins at 368 and 460 ms in metres. |
| `live.csv`, `feedback.csv` | One assignment per layout `i`, guide sign `s` and clock `k`. Direction is signed. `send_ms` measures the send return after the cue. `reply_ms` and `apply_wall` are elapsed wall ms from cue. `apply_sim`, `motor_sim`, `motion_sim` and `breach` are simulation ms from reset. Blank events were unobserved. `overlap` means the earlier tool result was outstanding. Feedback is an offline continuation at the recorded immediate handoff. |

Study panels have independent index spaces. Repeated clocks, directions, targets and receivers on a layout remain paired. A hash checks integrity of a published input. It cannot establish the identity of a model or substitute for independent replication.

## Three parcels and the contact board

The exact [stream reversal](../examples/reversal.py) uses nine equally weighted scenarios. At each date the two streams induce the same distribution of goal posteriors. Moving the shared approach changes the optimal ordering. At 1 ms, 298 of 320 simulated reflected pairs supported all required witnesses. At 0.03125 ms that number was 262. Only 244 pairs supported all six grids. Missing witnesses leave the full feasible set unresolved.

The [contact board](../examples/forecast.py) tests a stronger construction. The status says which line the next report will distinguish and is independent of the target. An agent that picks a bank before learning the direction can keep at most one point on each incompatible line. The costs at one retained bank are 1/3, 1/2 and 3/5 for 4, 9 and 16 goals. The 900 rows cover 48 primary placements × 15 settings and six repeated placements × 15 settings × two finer steps.

## The 512 text assignments

A standing instruction authorizes motion at 40 ms. A bulletin at 80 ms names the active scanner by confirming or reversing that instruction. The scanner distinguishes its two members at 368 ms, and the final identity is public at 460 ms. Each receiver is scored on the entire 820 ms contract.

* **Revise** starts a GPT-6.3 Astra high-effort text request at reset. The update enters the active request or a subsequent turn. **Fresh** submits both bulletins at 80 ms. These are asynchronous text trials.
* **Run** follows the initial side. **Brake** begins slowing at 80 ms. **Gate** stays neutral. At 160 ms all three use the final if available and otherwise the initial side. They accept later edits until the scanner reveal.
* **Now** grants immediate access during pursuit. **Late** withholds the edit from Gate until 268 ms. **Model** acts on actual drafts and finals, without preauthorized motion.

The primary Revise comparison at $k=64$ shows the cost of pursuit under reversal. Across reversals and confirmations a neutral Gate scored 45.70%, 7.42 points above Brake. A perfect fixed-template rule choosing at 160 ms scored 46.88%. The evidence supports a timing effect. It does not show superiority to a grammar or require in-request steering. The 57 measured motion reversals under Model all followed a subsequent turn.

For Figure 9 each blue row counts milliseconds from the update to the first certified exclusion of either opposite target. Run and Now share that prefix. Gate and Late also share theirs. Gold starts a different clock at scanner reveal. Each row is scaled by its own highest count. The 213 ms line is a comparison to a simple visual button press in [Woods et al.](https://doi.org/10.3389/fnhum.2015.00131). Dividing recorded delay by a factor is a budget calculation. It preserves the sampled answers.

## A command can arrive too early for immediate execution

On the 320-layout switch panel, both schedules have the correct instruction at 80 ms. The later one continues pursuit until 90 ms. Removing bracket contact alone reduces the 12.34-point gain to 1.48 points. That intervention changes the apparatus and serves as a diagnostic. The predicted collision indicator correctly classified 350 contacts and 2,210 noncontacts on the 1 ms active branches. The rule that delays only for predicted risk with improved clearance scored 47.19%, below the fixed 90 ms score of 47.93%.

If pursuit is required until control opens at $t$, optional waiting implies $1227/2560 \le V_{90} \le V_{80} \le 1/2$. The 90 ms witness gives the first inequality, copying it gives the second, and the scanner exclusions give the last. Earlier control access can add at most 2.07 points on this panel. Requiring the immediate 80 ms switch with this servo gives up between 12.34 and 14.41 points. All assignments here are reversals.

## Gemini Live and paired insertion

The historical study used Gemini Robotics ER 2 Streaming Preview with an explicit direction at 760 ms. The simulator evaluated next-tick access and access at or after 1.22 s under the same reply. All 384 directions were correct. There were 313 pre-boundary dispatches and 308 measured early trajectory changes over 0.05 mm. At $k=8$, immediate access completed 57/64 and segment access 0/64.

At $k=1$ and $k=2$ the direct scores were both zero. Before or at immediate takeover, 63/64 histories had breached at real time and none at half simulation speed. At the slower clock one feedback controller recovered 56 in replay. The other eight remain unresolved. [The local paired insertion](../experiments/insertion/) tests a separate fixed delivery schedule on 96 mirrored placements. [The optional live demo](gemini.md) exercises a new single-tool interface.
