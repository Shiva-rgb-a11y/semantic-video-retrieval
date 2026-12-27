# Checkpoint 3 experiment

## Results

[All 20 comparisons](comparison.csv) · [Before](baseline.jpg) · [After](../contact.jpg) · [Candidate diagnostics](audit.json) · [Visual labels](review.json)

| Split | Present / absent | Baseline false matches | Updated false matches | Genuine matches lost |
|---|---:|---:|---:|---:|
| Calibration | 7 / 2 | 2 | 0 | 0 |
| Reserved | 9 / 2 | 2 | 0 | 0 |
| Total | 16 / 4 | 4 | 0 | 0 |

Q14 and Q20 failed the subject check (cyclist gap 0.0569, bicycle gap 0.0622). Q16 and Q18 had no qualifying yellow patch. No decision depended on the minimum score alone. Q01–13 retained the original results, including the ambiguity about the distant bus for Q05. Q15 and Q17 show the sign and handbag. Q19 changed from 19.5 to 51.5 seconds in V4. The counts measure presence, so the original Q19 timing error is separate. These judgments come from visual review of the supplied footage, not official labels or a guarantee on unseen inputs.

The new CPU index took 127.06 seconds with cached weights and occupies 4,967,656 bytes, up 13,684 bytes. All original feature arrays, timestamps and IDs matched the previous index exactly. A second independent search reproduced the full output. Extra text probes increase query time.

## Protocol

Before editing, I ran the unchanged [Stage 2 snapshot](https://github.com/Shiva-rgb-a11y/semantic-video-retrieval/tree/9a03cb33e49e31edbe44490584d32cc67ae4638c) on all 20 requests against its four-clip index. [Frozen results](baseline.json) reproduce every earlier answer. Both runs use the same 480 candidate times. The evaluation labels describe evidence in the four supplied clips, and are never read by retrieval.

Calibration uses Q02, Q03, Q04, Q06, Q07, Q14, Q15, Q16 and Q19. These include a wrong-scene cyclist, a wrong-color vehicle, small positive objects and a handoff. The other eleven queries are reserved for a separate check with the Stage 3 rule fixed. This is a query split on shared footage. The query text was visible in the package and earlier checkpoints used the first thirteen examples, so this is not a blind test on new videos.

## Decisions

* A global score alone is inadequate. The nonexistent gym cyclist scored 0.308, above the real seated person at 0.248. Set a conservative floor at 0.22, about 0.03 below the weakest calibration positive. This guard targets weak retrieval, not all plausible near-misses. Regional and global scores have different scales.
* Check simple subject and scene nouns separately. For each probe, take the maximum CLIP cosine over full frames, difference crops and foreground regions. Reject if the archive maximum exceeds the winning clip maximum by more than 0.04. The cyclist probe peaked around 0.296 outside the gym versus 0.239 inside. The sign probe gave a gap of 0.009 for the genuine waiting-room sign. The threshold lies between those gaps. The check uses clip-level support to tolerate objects blurred in one frame.
* For explicit bright, vivid or neon colors, require a connected patch covering at least 0.025% of a 480 × 270 thumbnail somewhere in the candidate clip. Use OpenCV HSV hue distance at most nine with saturation ≥120 and value ≥140. This requires 33 pixels, intended to exclude isolated codec speckles. The lot contains a white coach and no qualifying bright yellow patch. Ordinary red or pink in shadow does not trigger this check. This threshold is a heuristic with no calibrated bright-color positive in the supplied subset.
* For exchanges, the initial clip stays fixed. Rerank its frames by averaging the initial score with the strongest single-view mean similarity to two prompts about touching hands and outstretched arms. Q19 motivated this adjustment. At 19.5 s the two people stand apart, while at 51.5 s their hands meet over the table. This is a timing correction, separate from deciding whether an exchange exists.

Search sees query text and indexed measurements only. A rejected answer has exactly id and status. The optional audit preserves the proposed frame and reasons even when the submitted result omits them.

## Limits

A high score can still describe a related object, particularly when the requested object is missing everywhere. A single-clip archive gives a zero cross-clip gap. A bright object elsewhere in the same clip can satisfy the color test, and shadows or small objects can defeat it. Neither clip-level check proves co-occurrence. Simple English phrase extraction can miss synonyms and complex relations. The handoff rule assumes visible hands and cannot rescue a wrong initial clip.
