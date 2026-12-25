"""A webpage for asking questions. Run: python -m rag.web, then open http://localhost:8000

POST /ask with {"question": "..."} returns the JSON described in answer.py; page.html draws it.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .pipeline import Rag

HTML = Path(__file__).with_name("page.html")
PAGE_PICTURE, FIGURE_PICTURE = re.compile(r"/pages/(\d{1,9})\.jpg"), re.compile(r"/figures/(\d{1,9}-\d{1,3})\.jpg")
LONGEST_QUESTION = 1000


class Handler(BaseHTTPRequestHandler):
    rag: Rag
    one_at_a_time = threading.Lock()

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status: int, message: str) -> None:
        self.reply(status, "application/json", json.dumps({"error": message}).encode())

    def do_GET(self) -> None:
        page, figure = PAGE_PICTURE.fullmatch(self.path), FIGURE_PICTURE.fullmatch(self.path)
        if self.path == "/":
            return self.reply(200, "text/html; charset=utf-8", HTML.read_bytes())
        picture = (self.rag.store.page_picture(int(page[1])) if page else
                   self.rag.store.figure_picture(figure[1]) if figure else None)
        if picture is None:
            return self.error(404, "Not found")
        self.reply(200, "image/jpeg", picture)

    def do_POST(self) -> None:
        if self.path != "/ask":
            return self.error(404, "Not found")
        try:
            size = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(min(size, 20_000)))["question"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.error(400, 'Send JSON like {"question": "..."}')
        if not 0 < len(question) <= LONGEST_QUESTION:
            return self.error(400, f"The question must have 1 to {LONGEST_QUESTION} characters.")
        try:
            with self.one_at_a_time:
                result = self.rag.ask(question)
        except OSError as problem:
            return self.error(502, f"The vision model did not answer: {problem}")
        self.reply(200, "application/json; charset=utf-8", json.dumps(result, ensure_ascii=False).encode())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    Handler.rag = Rag()
    print(f"Ready: http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
