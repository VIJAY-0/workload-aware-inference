"""Answer a question from page pictures, as blocks a webpage can draw in order.

The model writes only words, page numbers and figure labels. This code checks them and adds the links, titles
and sources, so the model can't invent a picture.
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from typing import Callable, Sequence

from PIL import Image

from . import config

NOT_FOUND = "The pages found do not contain the answer."

INSTRUCTIONS = """You answer questions about medicine regulation using only the page pictures provided.
Read charts, tables and diagrams carefully and take numbers exactly as shown. Never use outside knowledge.
Reply in JSON:
- "answered": false if the pages do not contain the answer, otherwise true
- "answer": one to three sentences that answer the question
- "pages": only the numbers of the pages where you read the answer
- "figure": the label of the one chart, picture or table that best supports the answer, such as "1A", or ""
- "explanation": one or two sentences on what that figure shows and how to read it, or "". Describe only what is
  visible in it, and write "this chart" or "this table", not its label"""

# Servers that support it force the reply into this shape, so it always parses.
SHAPE = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "pages": {"type": "array", "items": {"type": "integer"}},
        "figure": {"type": "string"},
        "explanation": {"type": "string"},
    },
    "required": ["answered", "answer", "pages", "figure", "explanation"],
    "additionalProperties": False,
}


def label_figures(pages: Sequence[dict]) -> dict[str, dict]:
    """Short labels for the model to choose from: 1A and 1B are the figures on page 1."""
    return {f"{number}{letter}": figure for number, page in enumerate(pages, 1)
            for letter, figure in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", page["figures"])}


def place(figure: dict) -> str:
    """Where a figure is on its page, in words."""
    x, y = (figure["x1"] + figure["x2"]) / 2, (figure["y1"] + figure["y2"]) / 2
    across = "left" if x < 0.4 else "right" if x > 0.6 else "middle"
    down = "top" if y < 0.35 else "bottom" if y > 0.7 else "center"
    return f"{down} {across}"


def shrink(picture: bytes, side: int) -> str:
    """A picture at the size the model gets, in the form the chat API takes."""
    with Image.open(io.BytesIO(picture)) as image:
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def request_body(question: str, pages: Sequence[dict], picture: Callable[[int], bytes],
                 side: int = config.PICTURE_SIDE) -> dict:
    """Instructions and pages come before the question, so a server can reuse pages it has already read."""
    labels = label_figures(pages)
    content: list[dict] = []
    for number, page in enumerate(pages, 1):
        listed = [f"{label} ({f['kind']}, {place(f)}{': ' + f['caption'] if f['caption'] else ''})"
                  for label, f in labels.items() if label[:-1] == str(number)]
        content.append({"type": "text", "text": f"Page {number}, from {page['title']}. "
                                                f"Figures: {', '.join(listed) or 'none'}"})
        content.append({"type": "image_url", "image_url": {"url": shrink(picture(page["page_id"]), side)}})
    content.append({"type": "text", "text": f"Question: {question}"})
    return {"model": config.ANSWER_MODEL, "temperature": 0, "max_tokens": config.ANSWER_TOKENS,
            "messages": [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": SHAPE}}}


def parse(reply: str) -> dict:
    """The model's JSON. If it is broken or cut off, whatever readable answer it has is kept."""
    try:
        found = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
        if isinstance(found, dict):
            return found
    except ValueError:
        pass
    started = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', reply)
    return {"answer": started.group(1) if started else "" if "{" in reply else reply.strip()}


def without_label(text: str, label: str, kind: str) -> str:
    """Our labels mean nothing to a reader, so "Figure 1A on page 1 shows" becomes "This chart shows"."""
    words = "this table" if kind == "table" else "this chart"
    text = re.sub(rf"(?:\b(?:the )?(?:figure|table|chart|picture)\s+)?\b{label}\b(?:\s+on page \d+)?", words, text,
                  flags=re.I)
    return re.sub(r"(^|[.!?]\s+)this", r"\1This", text)


def blocks(reply: dict, pages: Sequence[dict]) -> dict:
    """Turn the model's reply into checked blocks and sources."""
    text = str(reply.get("answer") or "").strip()
    sources = [{"number": n, "page_id": p["page_id"], "document": p["title"], "page": p["page_number"],
                "image": f"/pages/{p['page_id']}.jpg"} for n, p in enumerate(pages, 1)]
    if not text or reply.get("answered", True) is False:
        return {"answered": False, "blocks": [{"type": "text", "text": NOT_FOUND, "sources": []}], "sources": sources}

    listed = reply.get("pages")
    used = [n for n in dict.fromkeys(listed if isinstance(listed, list) else [])
            if isinstance(n, int) and 1 <= n <= len(pages)]
    out: list[dict] = [{"type": "text", "text": text, "sources": used}]
    label = str(reply.get("figure") or "").strip().upper()
    explanation = str(reply.get("explanation") or "").strip()
    figure = label_figures(pages).get(label)
    if figure:
        title = ": ".join(dict.fromkeys(t.rstrip(": ") for t in (figure["title"], figure["caption"]) if t))
        out.append({"type": "table" if figure["kind"] == "table" else "figure", "figure_id": figure["figure_id"],
                    "image": f"/figures/{figure['figure_id']}.jpg", "title": title,
                    "explanation": without_label(explanation, label, figure["kind"]), "source": int(label[:-1])})
    elif label and used:  # it pointed at something we did not cut out: show the whole page
        page = sources[used[0] - 1]
        out.append({"type": "page", "figure_id": None, "image": page["image"],
                    "title": f"{page['document']}, page {page['page']}", "explanation": explanation,
                    "source": used[0]})
    return {"answered": True, "blocks": out, "sources": sources}


def send(body: dict) -> tuple[str, dict]:
    """The model's reply, and how many tokens it took."""
    request = urllib.request.Request(f"{config.ANSWER_URL}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json",
                                      "Authorization": f"Bearer {config.ANSWER_KEY}"})
    with urllib.request.urlopen(request, timeout=config.ANSWER_TIMEOUT) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"], result["usage"]


def answer(question: str, pages: Sequence[dict], picture: Callable[[int], bytes]) -> dict:
    reply, usage = send(request_body(question, pages, picture))
    return {"question": question, **blocks(parse(reply), pages),
            "tokens": {"prompt": usage["prompt_tokens"], "answer": usage["completion_tokens"]}}
