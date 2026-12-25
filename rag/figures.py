"""Find the charts, pictures and tables on a page, cut them out, and read their titles and captions."""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np
from PIL import Image

from .config import FIGURE_MODEL

KINDS = ("picture", "table")
MIN_SCORE = 0.5
MIN_AREA = 0.03  # share of the page; smaller pictures are nearly always logos and icons
MARGIN = 0.008  # extra border around a cut-out, as a share of the page

Box = tuple[float, float, float, float]  # x1, y1, x2, y2, each from 0 to 1


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def inside(inner: Box, outer: Box) -> float:
    """How much of `inner` lies within `outer`, from 0 to 1."""
    shared = (max(inner[0], outer[0]), max(inner[1], outer[1]), min(inner[2], outer[2]), min(inner[3], outer[3]))
    return area(shared) / area(inner) if area(inner) else 0.0


def choose(found: list[dict]) -> list[dict]:
    """Pictures and tables worth keeping: the largest where they overlap, ordered from top to bottom."""
    kept: list[dict] = []
    wanted = [f for f in found if f["label"] in KINDS and f["score"] >= MIN_SCORE and area(f["box"]) >= MIN_AREA]
    for item in sorted(wanted, key=lambda f: -area(f["box"])):
        if all(inside(item["box"], k["box"]) < 0.7 for k in kept):
            kept.append(item)
    return sorted(kept, key=lambda f: (round(f["box"][1], 1), f["box"][0]))


def title_box(found: list[dict]) -> Box | None:
    """The page's title, or its highest heading if it has none."""
    for label in ("title", "section_header"):
        boxes = [f["box"] for f in found if f["label"] == label]
        if boxes:
            return min(boxes, key=lambda b: b[1])
    return None


def caption_box(figure: Box, found: list[dict]) -> Box | None:
    """The nearest caption just above or below the figure. One inside it is usually an axis label."""
    near = []
    for item in found:
        x1, y1, x2, y2 = item["box"]
        gap = max(y1 - figure[3], figure[1] - y2)
        if item["label"] == "caption" and -0.02 < gap < 0.08 and min(x2, figure[2]) > max(x1, figure[0]):
            near.append((gap, item["box"]))
    return min(near)[1] if near else None


def cut(image: Image.Image, box: Box) -> Image.Image:
    w, h = image.size
    return image.crop((int(max(0, box[0] - MARGIN) * w), int(max(0, box[1] - MARGIN) * h),
                       int(min(1, box[2] + MARGIN) * w), int(min(1, box[3] + MARGIN) * h)))


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def in_order(boxes: Sequence, texts: Sequence[str]) -> str:
    """Join recognised words as they are read: line by line, each from left to right."""
    lines: list[list[tuple]] = []
    spans = [(min(y for _, y in b), max(y for _, y in b), min(x for x, _ in b), t) for b, t in zip(boxes, texts)]
    for top, bottom, left, text in sorted(spans, key=lambda s: s[0] + s[1]):
        if lines and lines[-1][0][0] < (top + bottom) / 2 < lines[-1][0][1]:
            lines[-1].append((top, bottom, left, text))
        else:
            lines.append([(top, bottom, left, text)])
    return " ".join(word[3] for line in lines for word in sorted(line, key=lambda s: s[2]))


class FigureFinder:
    def __init__(self) -> None:
        import torch
        from rapidocr import RapidOCR
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        # Without the "max" limit it enlarges short, wide titles, which splits them into pieces.
        self.ocr = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                                    "Det.limit_type": "max", "Det.limit_side_len": 1280})
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        where = {"pretrained_model_name_or_path": FIGURE_MODEL.name, "revision": FIGURE_MODEL.revision}
        self.processor = AutoImageProcessor.from_pretrained(**where)
        self.model = AutoModelForObjectDetection.from_pretrained(**where).eval().to(self.device)

    def detect(self, images: list[Image.Image]) -> list[list[dict]]:
        """Every labelled box on each page: titles, text, captions, pictures, tables and so on."""
        import torch

        with torch.inference_mode():
            output = self.model(**self.processor(images=images, return_tensors="pt").to(self.device))
        names = self.model.config.id2label
        return [[{"label": names[int(label)].lower(), "score": round(float(score), 3),
                  "box": tuple(round(min(1.0, max(0.0, float(v))), 4) for v in box)}
                 for score, label, box in zip(page["scores"], page["labels"], page["boxes"])]
                for page in self.processor.post_process_object_detection(output, threshold=0.3)]

    def read(self, image: Image.Image, box: Box | None) -> str:
        """The words inside a box."""
        if box is None:
            return ""
        crop = cut(image, box)
        # Text recognition misses words that touch the edge, so add a plain border.
        framed = Image.new("RGB", (crop.width + 80, crop.height + 80), crop.getpixel((0, 0)))
        framed.paste(crop, (40, 40))
        found = self.ocr(np.asarray(framed)[:, :, ::-1])  # it expects blue, green, red
        return in_order(found.boxes, found.txts).strip()[:200] if found.txts else ""

    def figures(self, image: Image.Image, found: list[dict]) -> list[dict]:
        """The page's figures, ready to store."""
        items = choose(found)
        title = self.read(image, title_box(found)) if items else ""
        return [{"kind": item["label"], "box": item["box"], "title": title,
                 "caption": self.read(image, caption_box(item["box"], found)),
                 "picture": jpeg(cut(image, item["box"]))} for item in items]
