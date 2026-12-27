# Semantic video retrieval

Checkpoint 4 searches silent MP4s by natural language. Each answer is a single video ID, time in seconds and ranking score, or just an ID and NOT_FOUND. [24 public answers](answers.json) · [Contact sheet](contact.jpg) · [Performance and failures](stage4/REPORT.md)

## Reproduce

Use Python 3.12. Run from the repository root in a fresh virtual environment. The first run downloads [OpenAI CLIP ViT-B/32](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) into ~/.cache/clip. Set CLIP_CACHE to use a different directory containing ViT-B-32.pt. OpenCLIP verifies the published SHA-256 before use.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python main.py sheet --videos videos --answers answers.json --out contact.jpg
python -m unittest -v
```

Supply all four original MP4s together in videos/ or pass their directory directly. Leave the filenames intact for the supplied queries. Search accepts a JSON array of objects with id and text and preserves input order. It needs only the saved index, the text queries and model weights. Sheet generation separately seeks the selected timestamps in the local MP4s and checks that each decoded timestamp matches.

## Shared baseline

* Sample the first available frame at or just after each half-second boundary using OpenCV presentation timestamps. At 30 fps this embeds one frame in 15 and gives several opportunities to catch a multi-second crossing. Very short events can fall between samples. Sequential decoding still incurs codec work.
* Keep the full scene, including the edges, by resizing to 224 × 224. This distorts the aspect ratio. For a second view, difference consecutive grayscale samples at 320 × 180. Center a square with side one third of the shorter original dimension on the densest 25 × 25 patch of changed pixels. Fall back to the full view when motion is negligible. Camera motion and competing moving objects can mislead this heuristic.
* Encode both views with frozen [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B-32-quickgelu and OpenAI weights. Save two unit-normalized 512-dimensional float32 vectors, video ID and time per sample in frames.npz. The index contains no image pixels.
* Remove a leading retrieval verb and prefix the target with “a surveillance photo of”. For trailing before/after clauses, use the first clause as the visual target. Encode each earlier or later reference separately, splitting conjunctions and stripping trailing phrases such as "are gone". The parser expects the target first.
* Score every frame with **F + 0.55 × max(0, C − F)**, where F and C are cosine similarities of the normalized text embedding with the full frame and motion crop. A more informative crop can raise the ranking while retaining scene context. This is a similarity score, not a probability. Average three neighboring scores within each clip, replicating endpoints. For "after", average the target score with the mean of the best strictly earlier scores for each reference in that clip. For "before", look strictly later. If all clips have one sample, use the target alone. The best candidate goes through the evidence checks. Ties favor the earliest indexed frame.
* Exact search scales linearly in the number of samples and uses about 4 KiB per sample for vectors. CPU is the fallback when CUDA is unavailable.

## Temporal search and repeated queries

A leading before/after clause is moved behind the requested event. For a return to standing after bending, the model checks previous regional evidence and upward flow within the same video. The [report](stage4/REPORT.md) gives the timing windows. For other before/after queries the earlier or later peaks described above are used. Person interactions use [foreground scoring](regions.py). A [verification step](evidence.py) checks ranking strength, clip consistency and explicit vivid colors.

For new data, replace the video directory, rebuild the index and supply a JSON list of objects with id and text. No edits are needed. Keep one search process alive for repeated passes to benefit from caching. The cache is local to one invocation. Use these optional commands to reproduce the CPU comparison after indexing. Each runs one warm-up and three timed passes in the same process.

```sh
python main.py search --index index --queries queries.json --out stage4/uncached.json --cache-size 0 --benchmark stage4/baseline.json
python main.py search --index index --queries queries.json --out answers.json --benchmark stage4/final.json
python -m unittest -v
```

The snapshot tests compare the bundled public outputs with their benchmark files. Write custom answers to another filename to keep those fixtures intact. Historical evaluation scripts expect their own checkpoint files. Use the matching snapshot for each experiment.

## Earlier checkpoints

[Stage 3](https://github.com/Shiva-rgb-a11y/semantic-video-retrieval/tree/bc85324ee07ab8b1d07b2ff007eb5b50ee52d5c7) · [Stage 2](https://github.com/Shiva-rgb-a11y/semantic-video-retrieval/tree/9a03cb33e49e31edbe44490584d32cc67ae4638c) · [Stage 1](https://github.com/Shiva-rgb-a11y/semantic-video-retrieval/tree/89aefe7bdf7f0541ec4f44cfb00c7f336793a197)

## Attribution

The supplied clips are AI2SEE excerpts from MEVA by Kitware and IARPA, licensed under CC BY 4.0. [CREDIT.txt](CREDIT.txt) lists the original sources and edits. The contact sheet resizes and labels selected stills. No video files are included. The model is described in [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html).
