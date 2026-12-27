# Semantic video retrieval

Checkpoint 1 searches a collection of silent MP4s with natural language. Each result identifies one sampled frame by clip stem and presentation time in seconds.

## Reproduce

Use Python 3.12. Run from the repository root in a fresh virtual environment. The first run downloads [OpenAI CLIP ViT-B/32](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) into ~/.cache/clip. Set CLIP_CACHE to use a different directory containing ViT-B-32.pt. OpenCLIP verifies the published SHA-256 before use.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python main.py sheet --videos videos --answers answers.json --out contact.jpg
python -m unittest -v
```

Supply the original MP4s in videos/ or pass their directory directly. Leave the filenames intact for the supplied queries. Search accepts a JSON array of objects with id and text and preserves input order. It needs only the saved index, the text queries and model weights. Sheet generation separately seeks the selected timestamps in the local MP4s and checks that each decoded timestamp matches.

## Method

* Sample the first available frame at or just after each half-second boundary using OpenCV presentation timestamps. At 30 fps this embeds one frame in 15 and gives several opportunities to catch a multi-second crossing. Very short events can fall between samples. Sequential decoding still incurs codec work.
* Keep the full scene, including the edges, by resizing to 224 × 224. This distorts the aspect ratio. For a second view, difference consecutive grayscale samples at 320 × 180. Center a square with side one third of the shorter original dimension on the densest 25 × 25 patch of changed pixels. Fall back to the full view when motion is negligible. Camera motion and competing moving objects can mislead this heuristic.
* Encode both views with frozen [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B-32-quickgelu and OpenAI weights. Save two unit-normalized 512-dimensional float32 vectors, video ID and time per sample in frames.npz. The index contains no image pixels.
* Remove a leading retrieval verb and prefix the target with “a surveillance photo of”. For trailing before/after clauses, use the first clause as the visual target. Encode each earlier or later reference separately, splitting conjunctions and stripping trailing phrases such as "are gone". The parser expects the target first.
* Score every frame with **F + 0.55 × max(0, C − F)**, where F and C are cosine similarities of the normalized text embedding with the full frame and motion crop. A more informative crop can raise the ranking while retaining scene context. This is a similarity score, not a probability. Average three neighboring scores within each clip, replicating endpoints. For "after", average the target score with the mean of the best strictly earlier scores for each reference in that clip. For "before", look strictly later. If all clips have one sample, use the target alone. Return the global maximum as FOUND. Ties favor the earliest indexed frame. This checkpoint assumes a matching frame exists.
* Exact search scales linearly in the number of samples and uses about 4 KiB per sample for vectors. CPU is the fallback when CUDA is unavailable.

Reproduce the three intermediate runs on the same index.

```sh
python main.py search --index index --queries queries.json --out full.json --crop-weight 0 --no-temporal --no-smooth
python main.py search --index index --queries queries.json --out crops.json --no-temporal --no-smooth
python main.py search --index index --queries queries.json --out ordered.json --no-smooth
```

## Attribution

The supplied clips are AI2SEE excerpts from MEVA by Kitware and IARPA, licensed under CC BY 4.0. [CREDIT.txt](CREDIT.txt) lists the original sources and edits. The contact sheet resizes and labels selected stills. No video files are included. The model is described in [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html).

## Measured results

Windows, Python 3.12.5, Intel CPU, six PyTorch threads. The two supplied 30 fps clips yielded 120 samples each, 240 total and 480 encoded views. Building the 988,682-byte index took 68.76 seconds with cached weights, including model initialization, decoding and writing, excluding Python imports and download.

Warm single-query latency in input order was 68.8, 63.9, 65.2, 60.8 and 199.0 ms (median 65.2 ms). Timed after one warm-up, from prompt processing through top-1 selection, excluding model/index loading and JSON I/O. Q05 requires three text encodings. These are single-run measurements on the supplied queries.

| Query | Full frame only | With crops | With order | Final with smoothing |
|---|---|---|---|---|
| Q01 | V1 3.5 | V1 37.5 | V1 37.5 | V1 38.0 |
| Q02 | V2 19.5 | V2 19.5 | V2 19.5 | V2 20.0 |
| Q03 | V2 35.0 | V2 38.0 | V2 38.0 | V2 34.5 |
| Q04 | V1 23.0 | V1 37.5 | V1 37.5 | V1 31.0 |
| Q05 | V1 34.5 | V1 59.5 | V2 56.5 | V2 54.5 |

All times are seconds from the supplied MP4 start. [Answers](answers.json) and [contact sheet](contact.jpg).

**Error analysis.** Crops alone pushed Q03 toward the right edge where the rider was about to leave. Averaging neighboring scores favors a sustained view of the rider. On Q05, the indoor walker narrowly beat the outdoor one (0.2793 versus 0.2759) when the visual target was scored alone. The hypothesis was that removing the trailing clause lost the scene context. Restoring just the earlier-event evidence switched the winning clip, as the third run shows. A distant bus is still visible at the upper right after the foreground pass. The heuristic supports relative order but cannot prove absence or walking direction. These observations come from the development clips and do not establish accuracy on unseen data.
