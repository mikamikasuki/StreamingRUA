# Protocol records

The three files below preserve the experiment plans byte for byte. The dates are local freeze records in UTC. Their matching SHA-256 hashes check file identity. They do not provide third-party timestamp verification. Some filenames refer to collection scripts from the original environment. Use the public equivalents linked below.

| Plan | Frozen on 16 Dec 2026 (UTC) | Public entry point |
|---|---|---|
| [Paired triplets](triplets.md) | 10:47:20 | [Exact report comparison](../examples/reversal.py) and [grid outcomes](../data/triplets.csv) |
| [Contact board](board.md) | 12:07:42 | [Probe simulation](../experiments/board/) and [causal solver](../examples/forecast.py) |
| [80 vs 90 ms](switch.md) | 15:41:43 | [Interception simulation](../experiments/interception/) |

The triplet study tested a 1 ms integration step. Its six-grid comparison is exploratory. A duplicate variable name in the initial triplet analysis caused an exception before the first aggregate result. The corrected code distinguishes the target identity from its vertical coordinate. The contact-board verification canonicalized signed floating-point zeros when comparing independently regenerated references. See [the board notes](../experiments/board/README.md).

## Text updates

This is a public summary of the 512-trial design. The original local plan was frozen at 09:41:58 UTC on 16 Dec 2026, with SHA-256 `03aa14d2ab745cf68d6f70707c81e9739978b377969e9e7480160162865e98e1`. A separate history analysis was specified during collection at 12:49:06 UTC, before opening responses or scores. The summary itself was written after collection.

The assignment crossed 32 new layouts (seed 903261165), two directions, confirmation or reversal, two clocks and two service policies. Each Revise–Fresh pair used the same text in separate contexts, in randomized order. The primary comparison used Revise at clock ratio 64, including both in-request updates and continuations. Its score averaged four potential targets per assignment. Inference used 20,000 paired layout draws within eight fixed templates, seed 689411. Each draw retains all directions, grades and receivers of a sampled layout.

Let $d_b$ be Brake minus Run, with $b=1$ for reversal. The joint criterion required positive one-sided 95% lower limits for $d_1$, $d_1-d_0$, and Gate minus the geometric delayed-information ceiling. The last ceiling is 3/8 only after separation checks at 268, 368 and 460 ms. The [analysis](../scripts/analyze.py) reports the paired estimates and two-sided intervals. A trial without an answer remains in the completion denominator.

The timing distribution, the direction of the first certified exclusion relative to the final, and the sweep over fixed transfer times are descriptive follow-ups. The 80 and 90 ms switches were selected on those development data. The [independent switch plan](switch.md) froze both times and the collision test before generating its 320 layouts. The resulting 30,720 scores are simulated physical outcomes. No additional language service was sampled for that test.
