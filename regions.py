"""Fixed-camera foreground proposals and local movement cues."""
import cv2
import numpy as np

REGIONS = 3


def foreground(gray, background):
    # Join neighboring foreground pixels, but retain separate people when possible.
    mask = (cv2.absdiff(gray, background) > 27).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    return sorted((row for row in stats if row[4] >= 32 and row[3] >= 8),
                  key=lambda row: -row[4])[:REGIONS]


def flow_up(previous, current):
    if previous is None:
        return np.zeros_like(current, dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, .5, 3, 13, 3, 5, 1.2, 0)
    return np.maximum(0, -flow[..., 1] - .5 * np.abs(flow[..., 0]))


def regions(frames):
    # Bound memory even for long videos. Each block has up to 30 seconds.
    grays = [cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY) for f in frames]
    background = np.median(grays[::3], axis=0).astype(np.uint8)
    last = None
    for frame, gray in zip(frames, grays):
        up = flow_up(last, gray)
        last = gray
        views = []
        for x, y, w, h, _ in foreground(gray, background):
            cx, cy = x + w // 2, y + h // 2
            radius = int(np.clip(max(h, w) * .8, 26, 90))
            left = min(max(cx - radius, 0), 320 - 2 * radius)
            top = min(max(cy - radius, 0), 180 - 2 * radius)
            view = frame[2*top:2*top+4*radius, 2*left:2*left+4*radius]
            moving = up[y:y+h, x:x+w]
            rise = float(np.percentile(moving, 85))
            views.append((view, (cx / 320, cy / 180, w / 320, h / 180, rise)))
        yield views

def interaction_scores(text, local, geometry, ids, vector, encode, full, base):
    """Rerank person interactions using the same candidate times as the baseline."""
    import re
    text = text.lower().strip(" .")
    if local is None or not re.search(r"\b(person|someone|man|woman|child|pedestrian)\b", text):
        return None
    x, y, width, height, up = geometry.transpose(2, 0, 1)
    valid = height > 0
    if not valid.any():
        return None
    similarity = local @ vector
    spatial = re.search(r"\b(?:to the |on the )?(left|right) of\b", text)
    bend = re.search(r"\b(bending|bent|leaning) (over|toward|down)\b", text)
    if spatial:
        # Use the short subject caption for the region and the relation for the scene.
        subject = re.split(r"\b(?:standing|sitting|walking|running)\b", text[:spatial.start()])[0]
        subject = re.sub(r"^(find|show)( me)?\s+", "", subject.strip())
        side = 1 - x if spatial[1] == "left" else x
        if "pedestrian" in subject:
            subject = re.sub(r",?\s+visible$", "", subject)
            subject = "a surveillance photo of " + subject
        score = local @ encode(subject) + .5 * full[:, None] + .08 * side
    elif bend:
        # Remove clothing modifiers to give the pose and its object equal weight.
        pose = "a person " + text[bend.start():]
        score = (similarity + local @ encode(pose)) / 2
    elif re.search(r"\breach(?:es|ing)?\b", text):
        posture = "a person leaning forward"
        if re.search(r"\btable\b", text):
            posture += " over a table"
        contrast = encode(posture) - encode("a person standing upright")
        aspect = width * (320 / 180) / np.maximum(height, 1e-6)
        score = similarity + local @ contrast + .04 * np.minimum(aspect, .85) + .5 * base[:, None]
    elif re.search(r"\b(getting up|standing up|rising|stands up|gets up)\b", text):
        # Flow stored at t+1 measures the transition starting at t.
        near = (np.abs(x[:-1, :, None] - x[1:, None, :]) < .07)
        near &= np.abs(y[:-1, :, None] - y[1:, None, :]) < .2
        near &= (ids[:-1] == ids[1:])[:, None, None]
        motion = np.zeros_like(up)
        motion[:-1] = (up[1:, None, :] * near).max(axis=2)
        score = similarity + .5 * base[:, None] + .025 * np.minimum(motion, 2)
    else:
        return None
    return np.where(valid, score, -np.inf).max(axis=1)
