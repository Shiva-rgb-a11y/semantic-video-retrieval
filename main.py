"""Semantic retrieval over sampled MP4 frames."""
from time import perf_counter
PROCESS_START = perf_counter()

import argparse
from functools import lru_cache
from temporal import normalize_order, posture_scores
import json
import os
import re
from pathlib import Path

from evidence import handoff_scores, verify, vivid_areas
from regions import REGIONS, regions, interaction_scores
import cv2
import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageFont
from open_clip.pretrained import download_pretrained_from_url

MODEL = "ViT-B-32-quickgelu"
URL = "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STEP = 0.5


def load_model():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    weights = download_pretrained_from_url(URL, cache_dir=os.getenv("CLIP_CACHE"))
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=weights, device=DEVICE, image_resize_mode="squash"
    )
    return model.eval(), preprocess


def samples(path):
    cap = cv2.VideoCapture(str(path))
    previous = None
    target = 0.0
    count = 0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t + 1e-5 < target:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Decode failed at {t} in {path}")
            target = (int((t + 1e-5) / STEP) + 1) * STEP
            count += 1
            h, w = frame.shape[:2]
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
            crop = frame
            if previous is not None:
                mask = (cv2.absdiff(previous, gray) > 32).astype(np.float32)
                density = cv2.boxFilter(mask, -1, (25, 25))
                _, peak, _, (x, y) = cv2.minMaxLoc(density)
                if peak > 0.025:
                    side = max(1, min(h, w) // 3)
                    left = min(w - side, max(0, x * w // 320 - side // 2))
                    top = min(h - side, max(0, y * h // 180 - side // 2))
                    crop = frame[top:top + side, left:left + side]
            previous = gray
            yield t, frame, crop
    finally:
        cap.release()
    if not count:
        raise ValueError(f"No readable frames in {path}")


@torch.inference_mode()
def build(args):
    start = perf_counter()
    model, preprocess = load_model()
    paths = sorted(p for p in args.videos.iterdir() if p.suffix.lower() == ".mp4")
    if not paths:
        raise ValueError("No MP4 files found")
    ids, times, vectors, batch = [], [], [], []

    def flush():
        x = torch.stack(batch).to(DEVICE)
        vectors.append(model.encode_image(x, normalize=True).cpu().numpy())
        batch.clear()

    colors = []
    geometry, positions, global_rows, local_rows = [], [], [], []
    def encode(view):
        batch.append(preprocess(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))))
        if len(batch) == 16:
            flush()

    def add_regions(block):
        for views in regions(block):
            row = np.zeros((REGIONS, 5), dtype=np.float32)
            for j, (view, meta) in enumerate(views):
                positions.append((len(geometry), j))
                row[j] = meta
                local_rows.append(len(global_rows) + len(local_rows))
                encode(view)
            geometry.append(row)
        block.clear()

    for path in paths:
        block = []
        for t, frame, crop in samples(path):
            ids.append(path.stem)
            times.append(t)
            colors.append(vivid_areas(frame))
            offset = len(global_rows) + len(local_rows)
            global_rows.extend([offset, offset + 1])
            encode(frame)
            encode(crop)
            block.append(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
            if len(block) == 60:
                add_regions(block)
        if block:
            add_regions(block)
        print(path.stem, ids.count(path.stem), flush=True)
    if batch:
        flush()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "frames.npz"
    embeddings = np.concatenate(vectors)
    features = embeddings[global_rows].reshape(len(ids), 2, -1)
    local = np.zeros((len(ids), REGIONS, features.shape[-1]), dtype=np.float32)
    if positions:
        local[tuple(np.asarray(positions).T)] = embeddings[local_rows]
    print("Regional views", len(positions))
    np.savez(file, ids=ids, times=times, features=features, local=local,
             geometry=geometry, colors=colors, model=MODEL, weights=URL)
    print(json.dumps(dict(device=DEVICE, frames=len(ids), bytes=file.stat().st_size,
                          index_seconds=perf_counter() - start)))


def prompt(text):
    target = re.split(r"\b(?:after|before)\b", text, maxsplit=1, flags=re.I)[0]
    target = re.sub(r"^(find|show)( me)?\s+", "", target.strip(), flags=re.I)
    return "a surveillance photo of " + (target.strip(" .") or text)


def smooth(scores, ids):
    """Average over one second, replicating endpoints within each clip."""
    result = scores.copy()
    same = ids[1:] == ids[:-1]
    delta = np.diff(scores) * same / 3
    result[:-1] += delta
    result[1:] -= delta
    return result


def ordered_scores(text, ids, rank):
    parts = re.split(r"\b(after|before)\b", text, maxsplit=1, flags=re.I)
    target = rank(parts[0] or text)
    if len(parts) == 1 or not parts[0].strip():
        return target
    context = re.sub(r"\s+(?:are|is|have|has)\s+gone[.!?]*$", "", parts[2].strip(), flags=re.I)
    anchors = []
    for phrase in re.split(r"\band\b", context, flags=re.I):
        noun = re.sub(r"^(the|an?)\s+", "", phrase.strip(), flags=re.I)
        if noun:
            article = "an " if noun[0].lower() in "aeiou" else "a "
            anchors.append(rank(article + noun))
    if not anchors:
        return target
    evidence = np.stack(anchors)
    scores = np.full_like(target, -np.inf)
    # Each clip is contiguous in the saved index. Exclude the target frame itself.
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    for rows in np.split(np.arange(len(ids)), boundaries):
        if parts[1].lower() == "before":
            rows = rows[::-1]
        peaks = np.maximum.accumulate(evidence[:, rows], axis=1)
        scores[rows[1:]] = (target[rows[1:]] + peaks[:, :-1].mean(axis=0)) / 2
    return scores if np.isfinite(scores).any() else target


@torch.inference_mode()
def search(args):
    queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
    with np.load(args.index / "frames.npz", allow_pickle=False) as data:
        if data["model"] != MODEL or data["weights"] != URL:
            raise ValueError("Model mismatch, rebuild the index")
        ids, times, features = data["ids"], data["times"], data["features"]
        local = data.get("local")
        geometry = data.get("geometry")
        colors = data.get("colors")
    views = features if local is None else np.concatenate((features, local), axis=1)
    model, _ = load_model()
    tokenize = open_clip.get_tokenizer(MODEL)

    @lru_cache(maxsize=getattr(args, "cache_size", 512))
    def encode(text):
        tokens = tokenize([text]).to(DEVICE)
        return model.encode_text(tokens, normalize=True).cpu().numpy()[0]

    def rank(text):
        vector = encode(prompt(text))
        full, detail = (features @ vector).T
        scores = full + args.crop_weight * np.maximum(detail - full, 0)
        regional = interaction_scores(text, local, geometry, ids, vector, encode, full, scores)
        if regional is not None:
            return regional
        return smooth(scores, ids) if args.smooth else scores

    def sync():
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    def run_pass(record=False):
        answers, elapsed, rankings, audit = [], [], [], []
        for query in queries:
            sync()
            start = perf_counter()
            text = normalize_order(query["text"])
            scores = None
            if args.temporal:
                scores = posture_scores(text, ids, local, geometry, encode, rank, prompt)
            if scores is None:
                scores = ordered_scores(text, ids, rank) if args.temporal else rank(text)
            scores = handoff_scores(text, scores, ids, views, encode)
            i = int(scores.argmax())
            check = verify(text, scores, ids, views, colors, encode)
            candidate = dict(id=query["id"], status="FOUND", video_id=str(ids[i]),
                             time_s=round(float(times[i]), 6), score=float(scores[i]))
            if check["reasons"]:
                answers.append({"id": query["id"], "status": "NOT_FOUND"})
            else:
                answers.append(candidate)
            sync()
            elapsed.append(1000 * (perf_counter() - start))
            if record:
                audit.append({**candidate, **check})
                if getattr(args, "rankings", None):
                    rankings.append(scores)
        return answers, elapsed, rankings, audit

    sync()
    ready = perf_counter() - PROCESS_START
    answers, elapsed, rankings, audit = run_pass(record=True)
    if getattr(args, "benchmark", None):
        samples = []
        for _ in range(3):
            repeat, durations, _, _ = run_pass()
            if repeat != answers:
                raise RuntimeError("Answers changed between benchmark passes")
            samples.append(durations)
        metrics = dict(device=DEVICE, threads=torch.get_num_threads(), frames=len(ids),
                       index_bytes=(args.index / "frames.npz").stat().st_size,
                       cold_ready_s=ready, cold_first_answer_s=ready + elapsed[0]/1000,
                       query_ids=[q["id"] for q in queries], warmup_ms=elapsed,
                       warm_ms=samples, median_ms=float(np.median(samples)),
                       p95_ms=float(np.percentile(samples, 95)), cache=encode.cache_info()._asdict())
        args.benchmark.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print("Warm median / p95 ms", metrics["median_ms"], metrics["p95_ms"])
    if getattr(args, "audit", None):
        args.audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if rankings:
        np.savez(args.rankings, ids=ids, times=times, scores=rankings)
    print("First pass seconds", sum(elapsed) / 1000)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")


def sheet(args):
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    canvas = Image.new("RGB", (800, 498 * len(answers)), "#102030")
    draw = ImageDraw.Draw(canvas)
    for i, item in enumerate(answers):
        if item["status"] == "NOT_FOUND":
            draw.text((16, 498*i + 210), f"{item['id']}    /    NOT_FOUND",
                      font=ImageFont.load_default(size=32), fill="#ffce83")
            continue
        name, t = item["video_id"], item["time_s"]
        cap = cv2.VideoCapture(str(args.videos / f"{name}.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        cap.release()
        if not ok or abs(actual - t) > 0.001:
            raise ValueError(f"Could not recover {name} at {t}")
        draw.text((16, 498 * i + 10), f"{item['id']}    /    {name}    /    {t:.3f} s",
                  font=ImageFont.load_default(size=24), fill="white")
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(
            (800, 450)), (0, 498 * i + 48))
    canvas.save(args.out, quality=93)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    for name, fn, inputs in [
        ("index", build, ["videos"]), ("search", search, ["index", "queries"]),
        ("sheet", sheet, ["videos", "answers"])
    ]:
        command = commands.add_parser(name)
        command.set_defaults(run=fn)
        if name == "search":
            command.add_argument("--benchmark", type=Path)
            command.add_argument("--cache-size", type=int, default=512)
            command.add_argument("--audit", type=Path)
            command.add_argument("--rankings", type=Path)
            command.add_argument("--crop-weight", type=float, default=0.55)
            command.add_argument("--temporal", action=argparse.BooleanOptionalAction, default=True)
            command.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True)
        for flag in inputs + ["out"]:
            command.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.run(args)
