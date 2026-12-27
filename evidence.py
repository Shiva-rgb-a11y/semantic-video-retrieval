"""Evidence checks computed without consulting query IDs or source filenames."""
import re

import cv2
import numpy as np


HUES = {"red": 0, "orange": 15, "yellow": 30, "green": 60,
        "blue": 115, "purple": 140, "pink": 165}


def vivid_areas(frame):
    """Largest connected vivid patch in each hue bin, as a fraction of the frame."""
    thumb = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV))
    bright = (saturation >= 120) & (value >= 140)
    result = []
    for center in HUES.values():
        delta = np.abs(hue.astype(np.int16) - center)
        mask = (bright & (np.minimum(delta, 180 - delta) <= 9)).astype(np.uint8)
        areas = cv2.connectedComponentsWithStats(mask)[2][1:, 4]
        result.append(areas.max(initial=0) / mask.size)
    return np.array(result, dtype=np.float32)

MIN_SCORE = 0.22
MAX_GAP = 0.04
MIN_AREA = 0.00025
GENERIC = {"person", "someone", "people", "man", "woman", "child", "pedestrian",
           "exchange", "area", "scene", "view", "somebody"}


def concepts(text):
    """Extract a subject head and optional scene from simple noun phrases."""
    text = re.split(r"\b(?:before|after)\b", text.lower(), maxsplit=1)[0].strip(" .?!")
    text = re.sub(r"^(?:find|show|locate)(?: me)?\s+", "", text)
    parts = re.split(r"\b(?:on|in|inside|at|by|with|near|between|across|beside|wearing|"
                     r"riding|standing|walking|running|parked|driving|resting|passing|"
                     r"seated|holding|reaching|getting|bending|to|from|of|as)\b", text)
    words = re.findall(r"[a-z-]+", parts[0])
    if words and words[-1] not in GENERIC and words[-1] not in {"a", "an", "the"}:
        yield words[-1]
    scene = re.search(r"\b(?:in|inside|of) (?:the |a |an )?([a-z-]+(?: [a-z-]+){0,2})$", text)
    if scene:
        yield scene[1]


def handoff_scores(text, scores, ids, views, encode):
    """Within the most relevant clip, compare joint hand and arm evidence."""
    if not re.search(r"\b(exchange|handoff|handing|handshake|shaking hands)\b", text, re.I):
        return scores
    contact = encode("a photo of two people reaching across a table touching hands"
                     if "table" in text.lower() else "a photo of two people touching hands")
    extension = encode("a photo of a person with outstretched arms")
    support = (views @ ((contact + extension) / 2)).max(axis=1)
    clip = ids == ids[scores.argmax()]
    return np.where(clip, (scores + support) / 2, -np.inf)


def verify(text, scores, ids, views, colors, encode):
    """Return diagnostics for the highest ranked candidate, independent of its ID."""
    winner = int(scores.argmax())
    clip = ids == ids[winner]
    reasons = []
    if not np.isfinite(scores[winner]) or scores[winner] < MIN_SCORE:
        reasons.append("weak rank score")
    gaps = {}
    for concept in dict.fromkeys(concepts(text)):
        article = "an" if concept[0] in "aeiou" else "a"
        evidence = views @ encode(f"a photo of {article} {concept}")
        gap = float(evidence.max() - evidence[clip].max())
        gaps[concept] = gap
        if gap > MAX_GAP:
            reasons.append("stronger evidence elsewhere for " + concept)
    areas = {}
    for name in re.findall(r"\b(?:bright|vivid|neon)\s+([a-z]+)\b", text.lower()):
        if name in HUES and colors is not None:
            area = float(colors[clip, list(HUES).index(name)].max())
            areas[name] = area
            if area < MIN_AREA:
                reasons.append("no vivid " + name + " patch")
    return {"gaps": gaps, "areas": areas, "reasons": reasons}
