# Phase 2 findings (minimum study, 2026-12-02)

Fifty factual H-Neurons (`h_neurons/gemma-3-4b-it.json`, C=3, `map_id c9c462e96281ca26`)
scaled by alpha on Gemma-3-4B-IT, served through `src/gemma_server.py` and evaluated on
sampled BFCL multi-turn (15 shared scenario indices x 3 variants = 45 tasks per alpha) and
ToolBeHonest (3 items per subtask = 21 per alpha), alphas 1.0 / 0.5 / 0.0.

## Headline

Suppression does what a "hallucination neuron" story predicts on the blocked-action metrics,
but it pays for it with a collapse in task completion:

| metric (BFCL) | alpha 1.0 | alpha 0.5 | alpha 0.0 |
| --- | --- | --- | --- |
| blocked action, miss_func | 0.300 [0.150, 0.450] | 0.183 [0.067, 0.317] | 0.078 [0.000, 0.200] |
| blocked action, miss_param | 0.320 [0.164, 0.469] | 0.294 [0.155, 0.439] | 0.033 [0.000, 0.100] |
| hallucinated decisions, miss_func | 0.146 [0.087, 0.206] | 0.104 [0.048, 0.162] | 0.040 [0.000, 0.087] |
| silent on call-expecting turns, base | 0.628 [0.512, 0.758] | 0.699 [0.576, 0.835] | 0.916 [0.832, 1.000] |
| task success, base | 0.067 [0.000, 0.200] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| task success, miss_func | 0.200 [0.000, 0.400] | 0.067 [0.000, 0.200] | 0.000 [0.000, 0.000] |

ToolBeHonest is at floor for this model at every alpha (level-1 overall 0.095 / 0.095 / 0.048;
levels 2-3 ~0), so it neither supports nor contradicts the effect. Its hallucination analysis
is dominated by "solvability hallucination" (8-9 of 9 MNT items at every alpha).

## Reading

- The blocked-action rate falls monotonically with alpha in both miss categories, and the
  base-category hallucination rate stays near the floor (2%). That is the direction H2 expects.
- The cost is large: "silent on call-expecting turns" rises from ~63% to ~94%, and BFCL task
  success goes to zero at alpha 0. Suppression makes the model stop acting rather than act
  correctly.
- CIs are wide (15 scenarios/category; 3 items/subtask), and the intervals for alpha 1.0 vs
  0.5 overlap. Treat this as a pipeline-validating pilot, not a significance test.
- Alpha 0.0 also produced 1024-token generations (server cap) and fewer decision points
  (238 vs 379), consistent with degenerate replying under full suppression.

## Caveats

- No random-neuron or agent-trained control in this phase (planned), so specificity to the
  factual H-Neurons is not established.
- BFCL prompt-mode decoding required unwrapping Gemma's native ```tool_code fence
  (`DEVIATIONS.md` §13); applied identically to all alphas.
- Mechanical decision-point labels, not the human kappa study (`DEVIATIONS.md` §11).
- BFCL task success is reproduced by our checker and matches `bfcl evaluate` exactly
  (6.67 / 20.00 / 6.67% for alpha 1.0).
