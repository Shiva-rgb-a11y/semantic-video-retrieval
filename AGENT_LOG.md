# Agent log

**Instruction.** Build a reusable semantic index, search all clips for every query and verify the returned frames before publishing.

**Check.** Codex ran search in a separate process and inspected the labeled results. With motion crops and no temporal context, Q05 selected an indoor walker at V1 59.5 s. Running the same search with earlier-event evidence moved it to V2 56.5 s. Adjacent frames showed the pedestrian moving left.

**Decision.** Keep the same-clip temporal check and test it with synthetic scores where the strongest prior event is in the wrong clip. Use a three-sample mean to reduce isolated peaks, then inspect the new winners. Direction was verified visually.
