# Agent log

**Instruction.** Build a reusable semantic index, search all clips for every query and verify the returned frames before publishing.

**Check.** Codex ran search in a separate process and inspected the labeled results. With motion crops and no temporal context, Q05 selected an indoor walker at V1 59.5 s. Running the same search with earlier-event evidence moved it to V2 56.5 s. Adjacent frames showed the pedestrian moving left.

**Decision.** Keep the same-clip temporal check and test it with synthetic scores where the strongest prior event is in the wrong clip. Use a three-sample mean to reduce isolated peaks, then inspect the new winners. Direction was verified visually.

## Checkpoint 2

**Instruction.** Run the frozen checkpoint on all four clips before edits. Inspect a miss and test a change.

**Check.** Codex inspected the original frames around the bent pose, the reaching motion and the chair rise. The first ranker chose an upright person for Q11. The revised foreground proposals retained a stationary subject in a synthetic test. The four-clip replay matched the frozen JSON.

**Decision.** Keep regional scoring for supported interactions and retain the baseline for ordinary scene and object queries. Document the extra indexing cost and the limits of the hand-designed cues.
