# Checkpoint 2 experiment

## Prediction recorded before implementation

Frozen commit 89aefe7bdf7f0541ec4f44cfb00c7f336793a197 on the four-clip collection put Q11 at V1 59 s. The black-clad walker is upright. In V4 around 27–34 s the subject folds over a floor bag and holds the pose while another person stands alongside. The single difference crop can follow a bystander or miss the stationary bent pose. A crop based on deviation from a longer-term background should retain the subject during the hold. I predict a move to V4 within that interval. Check by comparing the same candidate timestamps with and without regional scoring.

## Results on the four supplied clips

Both runs sampled the same 480 timestamps (2 Hz, 120 per clip). The frozen search ran before edits with the combined queries. The baseline JSON is preserved [here](baseline.json). See [the new answers](../answers.json), [paired frames for Q01–05](earlier.jpg), [paired frames for Q06–13](details.jpg) and [ranks for the union of both top threes](ranks.csv). Rank 1 is best. Each row below shows the rank change for the final frame.

| Query | Frozen winner | Regional winner | Rank change | Visual check |
|---|---|---|---|---|
| Q01–05 | Same as Stage 1 | Unchanged | 1 → 1 | The two new clips did not displace any earlier answer. Q05 still has a distant bus. |
| Q06 | V1 31 | V1 31 | 1 → 1 | Patterned pack on the rear right black bench. |
| Q07 | V2 40 | V2 40 | 1 → 1 | Small dark red hydrant above the parked cars on the left. |
| Q08 | V3 56.5 | V3 56.5 | 1 → 1 | Silver containers on the left table. |
| Q09 | V4 56.5 | V4 56.5 | 1 → 1 | Orange packets at the near edge of the table. |
| Q10 | V3 14 | V3 5.5 | 30 → 1 | The red top now appears left of the leftmost chair. Previously it overlapped the chair block horizontally. |
| Q11 | V1 59 | V4 33 | 180 → 1 | The subject bends over the floor bag. Shoes and hair are easier to check in adjacent frames. |
| Q12 | V3 55.5 | V3 43.5 | 40 → 1 | Arm extended to the drink table, versus standing beyond it. |
| Q13 | V4 9 | V4 9.5 | 3 → 1 | Mid-rise between the seated and upright poses. The original frame is near the onset. |

These are development observations. The clips informed prompt and coefficient selection. No hidden labels or independent accuracy estimate were available. The unchanged small-object answers used the original ranker. Their visibility does not prove that CLIP localized the objects.

## What changed

For each block of up to 60 samples, build a grayscale median background from every third sample at 320 × 180. Threshold differences above 27, close small gaps and encode up to three large connected foreground regions with context. Compute Farnebäck optical flow between adjacent samples within the block. Store the 85th percentile of positive upward motion after penalizing horizontal movement. CLIP weights, sample times and the two original views stay fixed.

For supported person interactions, take the maximum regional score per frame. Skip empty proposals. If no regions exist anywhere, use the baseline. Short poses bypass temporal smoothing. Let R be the cosine for the original prompted query on a region, F the full-frame cosine and B the original unsmoothed two-view score.

* Left/right relations use a short subject caption on the crop plus 0.5 F and 0.08 times the normalized horizontal preference. This is a camera-position prior. It can fail when the reference object is off-center.
* Bending averages R with a caption retaining the pose and object but dropping clothing modifiers. For Q11 the best raw regional similarity also landed at V4 33 s. The expanded ranking supports the prediction, though the full experiment changes cropping and scoring together.
* Reaching uses R + 0.5 B plus the cosine difference between leaning forward and standing upright, with an extra 0.04 times the width/height ratio capped at 0.85. This favors extended poses but can confuse unrelated leaning.
* Rising uses R + 0.5 B plus 0.025 times the strongest nearby upward motion in the next sample, capped at two pixels. Neighboring centers must be within 7% of frame width and 20% of height in the same clip. A nearby moving bystander can still influence the result.

The scores are for ranking within a query. No clip IDs, query IDs, reference times or answer lookups drive retrieval. Moving cameras, a subject present through most of a block, block boundaries and unseen phrasing are limitations.

## Cost and verification

CPU, six PyTorch threads, cached OpenAI ViT-B/32 weights, one run per configuration. Index timing includes model load, decode, encoding and serialization. Warm latency includes text encoding and ranking after one warm-up, excluding file loading and JSON output.

| Metric | Frozen | Regional |
|---|---:|---:|
| Encoded images | 960 | 2,207 |
| Build time | 60.51 s | 276.62 s |
| Disk index | 1,975,562 bytes | 4,953,972 bytes |
| Median warm latency, 13 queries | 62.88 ms | 144.75 ms |

Storage grew 2.51×. The buffered color frames add up to about 40 MiB for 60 frames at 640 × 360. Wall times varied under local CPU load. A later baseline replay measured 117 ms median, so the raw difference cannot be attributed entirely to the algorithm. The regional prompts add up to two extra text encodings. No new packages were needed.

To recreate the rank audit after building both indexes as in the README, use the current search on both. Without regional features it replays the shared baseline. The replay reproduced all frozen answer fields exactly on this machine. The global vectors were identical across both indexes and every score for Q01–09 was unchanged.

```sh
python main.py search --index baseline-index --queries queries.json --out replay.json --rankings old.npz
python main.py search --index index --queries queries.json --out answers.json --rankings new.npz
python compare_ranks.py old.npz new.npz
```

The comparison checks candidate identities and timestamps and verifies each winning time and score against the saved answers. The regression tests in test_regions.py simulate a held pose with a moving bystander and distinguish upward from downward displacement.
