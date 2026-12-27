# Agent log

**Instruction.** Build a reusable semantic index, search all clips for every query and verify the returned frames before publishing.

**Check.** Codex ran search in a separate process and inspected the labeled results. With motion crops and no temporal context, Q05 selected an indoor walker at V1 59.5 s. Running the same search with earlier-event evidence moved it to V2 56.5 s. Adjacent frames showed the pedestrian moving left.

**Decision.** Keep the same-clip temporal check and test it with synthetic scores where the strongest prior event is in the wrong clip. Use a three-sample mean to reduce isolated peaks, then inspect the new winners. Direction was verified visually.

## Checkpoint 2

**Instruction.** Run the frozen checkpoint on all four clips before edits. Inspect a miss and test a change.

**Check.** Codex inspected the original frames around the bent pose, the reaching motion and the chair rise. The first ranker chose an upright person for Q11. The revised foreground proposals retained a stationary subject in a synthetic test. The four-clip replay matched the frozen JSON.

**Decision.** Keep regional scoring for supported interactions and retain the baseline for ordinary scene and object queries. Document the extra indexing cost and the limits of the hand-designed cues.

## Checkpoint 3

**Instruction.** Preserve the four-clip baseline before changes, then reject unsupported requests and evaluate separately on reserved queries.

**Check.** Codex inspected the baseline winners and nearby original frames. The gym cyclist outscored several true positives despite the missing bike. For Q19 the baseline showed separated hands. The revised frame shows contact across the table. Repeated search reproduced the same 20 results.

**Decision.** Use cross-clip concept support and explicit bright-color checks alongside the low-score guard. Keep the handoff correction separate in the analysis. Report the nine calibration and eleven reserved queries separately.

## Checkpoint 4

**Instruction.** Preserve the previous predictions, diagnose order errors and benchmark repeated search without dropping verification.

**Check and decision.** Codex proposed and retained prompt embedding caching after checking exact parity across all 24 answers. Encoder calls fell from 220 to 52. The report includes the first-pass and cold numbers because repeated prompts exaggerate the gain for new requests. Reviewing V2 28.5 s and V1 3 s also exposed the two errors analyzed in the [report](stage4/REPORT.md).
