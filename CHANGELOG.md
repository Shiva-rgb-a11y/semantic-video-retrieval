# Changelog

## Checkpoint 1

Added index, search and contact-sheet commands, a full-frame comparison, motion crops, same-clip temporal ranking, local smoothing and regression tests.

## Checkpoint 2

Combined both question sets. Added foreground regions, motion and pose cues, two regression tests, paired contact sheets and a rank audit. The frozen comparison uses commit 89aefe7bdf7f0541ec4f44cfb00c7f336793a197 with all four clips. See [the report](stage2/REPORT.md).

## Checkpoint 3

Added 7 queries, evidence-based rejection, handoff reranking, color summaries, optional decision diagnostics, automated tests and a comparison against the frozen Stage 2 results. Rebuild the index to enable all checks. See [the experiment](stage3/REPORT.md).

## Checkpoint 4

Added the complete 24-query list, leading-clause handling, posture transitions, pedestrian prompt cleanup, bounded text caching, paired timing runs and regression tests. The index and dependencies are unchanged. See the [short report](stage4/REPORT.md).
