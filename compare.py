"""Pair the two ranked #1 frames for each query, preserving the JSON order."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def compare():
    folder = Path("stage2")
    runs = [folder / "baseline", Path("answers")]
    rows = [json.loads(p.with_suffix(".json").read_text()) for p in runs]
    if [r["id"] for r in rows[0]] != [r["id"] for r in rows[1]]:
        raise ValueError("Query IDs or order differ")
    images = [Image.open(folder / "baseline.jpg"), Image.open("contact.jpg")]
    if any(image.size != (800, 498 * len(rows[0])) for image in images):
        raise ValueError("Rebuild both sheets with main.py sheet")
    for name, start, stop in [("earlier", 0, 5), ("details", 5, len(rows[0]))]:
        canvas = Image.new("RGB", (1612, 70 + (stop-start)*498), "#112031")
        draw = ImageDraw.Draw(canvas)
        for column, (image, title) in enumerate(zip(images, ["Frozen baseline", "Regional scoring"])):
            x = column * 812
            draw.text((x+16, 14), title, fill="#73edcd", font=ImageFont.load_default(size=32))
            canvas.paste(image.crop((0, start*498, 800, stop*498)), (x, 70))
        canvas.save(folder / (name + ".jpg"), quality=93)


if __name__ == "__main__":
    compare()
