# Measuring an instruction revision during robot motion

One assignment can produce a correct tool call, two different physical motions and no completed task. Version 1.0.1 of this offline evaluator keeps those events linked. It runs on Python 3.12 using the standard library.

```sh
python3 measured.py
python3 revision.py synthetic.jsonl
python3 -B -m unittest -v
```

The numerical table [live.csv](../../data/live.csv), adapted by `measured.py`, contains measured event fields from 384 Gemini Live sessions with explicit correction directions in simulated Panda insertion. These are the original two online receivers under a shared reply. The example `synthetic.jsonl` exercises draft, confirmation, switch, second correction, incorrect, incomplete, rejected and absent outputs. These eight generated examples test software behavior only.

## Instrument a new agent

1. Define success before collecting any service outputs. Freeze the monitor, deadline, motion thresholds, eligible response grammar and actuator permissions. Select the independent sampling block, assignment roster and all comparisons. Record how late, rejected or missing answers are handled. Score the actual plant even if the service fails.
2. Record one JSON object per assigned service history. Use one monotonic host clock and a second clock for the simulated or physical plant. Record the nominal pace separately. Preserve observed timestamps in their own clock domains. Keep every bulletin in order, including a draft that never becomes actionable.
3. For a common reply serving multiple receivers, instantiate a receiver slot for each controller. This comparison requires the same exogenous inputs to the service under all receivers. If actions change the camera or later cues, sample the interactive policies separately or bound the unobserved counterfactual. A previous response can become a replay input only under an explicit assumption about this dependence.
4. Compare the motor output and tip trajectory to an incumbent motion from a matched state. Record the first threshold crossing, including its unit and the sample convention. For a reversal, give the physical velocity in a signed axis from takeover until the next independent decision or censoring event. Keep the authorized direction distinct from the measured direction.
5. Run `python3 revision.py my_log.jsonl`. Check the assignment roster against the output counts, including missing service answers, partial plant records and unobserved eligibility. The script cannot detect a completely omitted assignment without an external roster. Call `evaluate(record)` from `revision.py` to examine each update index alongside the original record.

## Trace format

[JSON Schema v1](schema.json) describes a signed one-axis correction task. Times are milliseconds. A wall timestamp uses one common origin per assignment. Plant times run from episode start. Omit unavailable optional fields or use JSON null where allowed. Extra fields may carry provenance, observation digests, template, policy and service version, physical trajectory identifier or a schedule key. Avoid raw conversation text, credentials and personal identifiers.

| Fields | Interpretation |
|---|---|
| `version`, `id`, `block` | Version 1, unique assignment key and independent scene key. Repeated clocks, signs and alternative receivers share the scene key. |
| `service`, `task`, `mode`, `condition` | Grouping fields. Distinguish real native streaming, asynchronous text, frozen decisions, replay and synthetic data. Encode condition factors such as clock dilation and route assignment. |
| `cut_sim`, `end_sim`, `epsilon_mm_s` | Prespecified decision tick, terminal task time and optional reversal deadband. Default deadband is 1 mm/s. |
| `updates` | Ordered visible change opportunities. One entry per expected command. Use the direction relative to the plant axis. Record at most one actionable output per slot. For repeated edits use further slots and retain their link to the same assignment. |
| `kind`, `truth`, `answer` | Bulletin type, desired and decoded direction as −1 or +1. Only a valid decoded direction gets a non-null answer. Ambiguous prompts require a separately defined evaluation label. A missing answer is different from a deliberate pause. |
| `status`, `ack`, `ack_wall` | Decoding outcome and transport receipt requirement. An accepted or rejected receipt needs its observed timestamp. When a receipt is required but absent use `missing`. With no such gate use `not_required`. |
| `capture_sim`, `capture_wall`, `send_wall`, `send_return_wall`, `reply_wall` | Simulated and wall time when the cue becomes available, optional host send start and return, and host receipt of the command or final incomplete output. Missing responses carry no reply time. Send return is not evidence of internal reading. |
| `eligible_sim`, `result_outstanding`, `route` | Optional first observed common receiver tick exposing the usable answer, host observation that the previous tool result had yet to be sent, and observed route. Preserve route failures. Record a tick only when instrumented. |
| `receivers` | One named execution per controller, each with `events` aligned one-to-one with updates and `grades` evaluated from its own trajectory. |
| `permission_sim`, `apply_sim`, `apply_wall` | Earliest permitted plant tick for the update, and actual dispatch measured on both clocks. Leave application fields absent if the response was never used. A preloaded standing instruction is not a service-issued command. |
| `motor_sim`, `motion_sim` | First departure of motor and tip from an explicit reference under the same precursor motion. These event times can differ by many physics steps. Do not attach later effects to superseded edits. |
| `old`, `origin`, `through_sim`, `velocity` | If an incumbent exists, record its signed direction and source. When switching from it, supply [plant time, velocity in mm/s] pairs starting at application. End no later than the last permitted observation tick or a further edit. Unknown velocity is distinct from a censored crossing. |
| `grades`, `breach_sim` | Binary full-contract scores on equally weighted outcomes for the receiver. A null grade leaves the receiver score unknown. A breach tick denotes the end of the first violating interval in a single monitored outcome. |

The script checks temporal consistency and dependencies between fields. The JSON Schema supplies structural constraints. For a valid command with a required receipt, availability is the later host timestamp of the two. The adapter must check response provenance, request identity, parsing and any transport-specific eligibility requirements before logging a usable command. A response classified as valid need not be correct. A receipt need not imply generation with the new evidence. The evaluator never divides wall latency by dilation to synthesize an eligibility tick.

## Reading the scores

Most counts describe the **last** bulletin in each record. `correct_history` retains the linked sequence, with one for a correct usable direction and zero for every other outcome. `correct` counts correct usable answers over assigned histories. `correct_if_usable` conditions on usable replies only. A reply after the task ends can contribute to semantic success but has no dispatch. A recorded eligibility exactly at the cut is timely. Dispatch and motion count as earlier only strictly before the cut. `eligibility_unknown` reports usable replies without a measured poll. `prior_breach_known` counts recorded violations through dispatch. Missing breach instrumentation cannot prove safety.

Motor departure, tip departure and velocity samples share one observation limit. It is the earliest of `through_sim`, the next actual dispatch to this receiver and the task horizon. A missing or unused update does not close the interval. Record only measurements available by this limit. A measurement at the dispatch boundary belongs to the previous edit only if observed before the replacement takes effect. For interval-start labels that would otherwise span the boundary, set `through_sim` to the previous observed tick. If a threshold has yet to be crossed at that point, omit its timestamp. The evaluator rejects late measurements to prevent assigning the effects of a replacement to its predecessor.

A commanded switch is a measured reversal only when velocity at takeover points in the old direction beyond the deadband and later crosses it in the new direction. Report restarts from near-zero speed separately. Delay medians condition on the event and carry their sample size. Censored records remain in the counts. A stationary initial condition, prior alignment, unavailable telemetry and a change that fails to happen have different codes.

`score` averages completed grade vectors over assignments with known grades. `graded` and `n` must both be reported. `correct_then_pass` requires a correct last update and all recorded outcomes to pass. Pairwise contrasts average paired assignments within each block, then weight complete paired blocks equally. For partial data the output shows paired counts and represented blocks. There is no automatic causal or inferential interpretation. Repeated outcomes within an assignment are dependent.

## Where to extend

For multiclass commands preserve the ordered history, replace the signed decoder and define a task-specific physical transition event. For hidden outcomes with unequal probabilities, replace the equal-weight grade mean by the declared conditional mixture. To estimate a correction window, branch from an identical monitored state, vary dispatch at fixed reply and recovery policy, and evaluate the entire contract at every tested tick. Keep noncontiguous passes. To claim that no suffix can help requires a prior irreversible violation or a separate feasibility exclusion. See [the experiment guide](../../docs/evidence.md) for the clock definitions and comparison groups.
