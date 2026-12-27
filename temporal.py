"""Temporal language and short posture transitions on half-second samples."""
import re

import numpy as np


def normalize_order(text):
    """Rewrite a leading temporal clause so the requested action is first."""
    match = re.match(r"^\s*(after|before)\s+([^,]+),\s*(.+)", text, re.I)
    if not match:
        return text
    link, anchor, target = match.groups()
    return f"{target.rstrip(' .')} {link.lower()} {anchor}"


def transition_scores(ids, target, anchor, upward):
    """Look for bend, rise, then the settled pose, all within one clip."""
    result = np.full_like(target, -np.inf)
    for lag in (2, 3):
        if len(ids) <= lag + 1:
            continue
        for distance in range(4, 7):
            if len(ids) <= distance:
                continue
            same = ids[distance:] == ids[:-distance]
            rise = np.minimum(5, upward[distance-lag:-lag])
            combined = (target[distance:] + anchor[:-distance]) / 2 + .02 * rise
            result[distance:] = np.maximum(result[distance:], np.where(same, combined, -np.inf))
    return result


def posture_scores(text, ids, local, geometry, encode, rank, prompt):
    if local is None or geometry is None:
        return None
    parts = re.split(r"\bafter\b", text, maxsplit=1, flags=re.I)
    if len(parts) != 2 or not re.search(r"\b(upright|standing|stands)\b", parts[0], re.I):
        return None
    if not re.search(r"\b(bending|bent|crouching|stooping)\b", parts[1], re.I):
        return None
    anchor = local @ encode(prompt("a person " + parts[1].strip()))
    anchor = np.where(geometry[:, :, 3] > 0, anchor, -np.inf).max(axis=1)
    scores = transition_scores(ids, rank(parts[0]), anchor, geometry[:, :, 4].max(axis=1))
    return scores if np.isfinite(scores).any() else None
