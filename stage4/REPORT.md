# Checkpoint 4 | Event order and repeated search

## Controlled experiment

Repeated CLIP text encoding dominated warm search. I tested a process-local least-recently-used cache of up to 512 normalized text embeddings, keyed by the exact prompt. Both runs used the same Stage 4 scorer, 24 public queries in file order, V1–V4 index, CPU and six PyTorch threads. Only cache capacity changed. The [Stage 3 predictions](stage3.json) are a separate quality baseline.

| Measurement | [No cache](baseline.json) | [512 entries](final.json) |
|---|---:|---:|
| Cold start to ready | 29.899 s | 45.384 s |
| Cold start to first answer | 30.421 s | 46.188 s |
| First full pass, query work | 15.141 s | 13.962 s |
| Warm median | 725.195 ms | 0.928 ms |
| Warm p95 | 1,147.577 ms | 8.524 ms |
| Text encoder calls across four passes | 220 | 52 |

**Shared index.** The unchanged Stage 3 indexer sampled 480 frames at 2 Hz from four one-minute clips. Its measured build took 127.06 s and produced 4,967,656 bytes. The single shared build included loading cached OpenAI ViT-B/32 weights, decoding, motion and color analysis, encoding 960 full/difference views and 1,247 foreground views at 224 × 224, and writing the index. No image features were recomputed during search.

**Timing.** Each fresh Python process starts the clock before heavy imports. Ready includes imports, query/index reads, model loading and tokenizer setup. Cold first answer adds the first query. Excludes interpreter launch, downloading weights, output serialization and contact-sheet rendering. No OS cache flush. One full warm-up precedes three measured passes. Median and linear p95 pool 72 individual wall-clock times per configuration. Each includes prompt preparation, text encoding on misses, frame scoring, temporal reasoning, rejection checks and answer assembly. The JSON files contain every sample. CUDA synchronization is implemented but these runs used CPU.

**Trade-off.** All 24 [uncached outputs](uncached.json) exactly matched the [final outputs](../answers.json), including scores. All repeated passes were checked. The first 20 answers also matched Stage 3. The 52 cached vectors require about 104 KiB of float32 payload plus keys and Python overhead. No frame scores, decisions or answers are cached. The warm result describes repeated prompts in one process. New prompts, evictions and fresh CLI launches pay encoding cost. Startup was slower in the cached run. One run per mode under variable system load cannot establish a startup effect.

## Evidence and two failures

* **Q21.** Stage 3 chose V2 28.5 s. A frontal cyclist at the far left satisfied the position bias. I shortened the pedestrian crop prompt by removing the dangling visibility clause and used the same surveillance framing as the global encoder. At V2 56.5 s the pedestrian is clearly left of the red SUV and moves left between 55.5 and 57.5 s. This is still an image-side prior, not an explicit vehicle detector.
* **Q23.** Stage 3 chose V1 3 s. The leading “After” left no target before the split. I normalized the clause order and tested a bend-to-upright transition. The score averages the current target and strongest regional bend 2–3 s earlier, then adds 0.02 times upward flow 1–1.5 s earlier capped at five pixels. All three observations must share a clip. At V4 33.5 s the customer bends over the bag, rises around 35.5 s and is upright lifting the shoulder strap at 36.5 s. Another person moving nearby could supply the flow. No identity tracking is assumed.

**Other checks.** For Q22 the bus crosses in front of the orange lift at V2 19 s, before the cyclist visible at 28.5 s. For Q24 the person in light blue is at the table by V3 44 s. The dark-clothed walker moves left across the floor from 52 to 54 s. The answer is 53 s. The ordering rule uses strictly earlier or later same-clip peaks. These are visual checks on the supplied footage, not hidden-set results.
