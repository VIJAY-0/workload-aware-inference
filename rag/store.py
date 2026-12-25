"""The database: one SQLite file with the pages, figures and vectors. No other file runs SQL."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import DATABASE

# Pictures come last in their tables, so reading the other columns doesn't load them.
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    page_id     INTEGER PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents,
    page_number INTEGER NOT NULL,              -- starts at 1
    text        TEXT NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    picture     BLOB NOT NULL,                 -- JPEG
    UNIQUE (doc_id, page_number)
);
CREATE TABLE IF NOT EXISTS figures (
    figure_id TEXT PRIMARY KEY,                -- page_id-number, such as 1787-1
    page_id   INTEGER NOT NULL REFERENCES pages,
    kind      TEXT NOT NULL CHECK (kind IN ('picture', 'table')),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,  -- place on the page, 0 to 1
    title     TEXT NOT NULL,
    caption   TEXT NOT NULL,
    picture   BLOB NOT NULL                    -- JPEG
);
CREATE INDEX IF NOT EXISTS figures_by_page ON figures (page_id);
CREATE TABLE IF NOT EXISTS figure_scans (      -- pages already searched for figures, including those with none
    page_id INTEGER PRIMARY KEY REFERENCES pages
);
CREATE TABLE IF NOT EXISTS vectors (
    model   TEXT NOT NULL,
    page_id INTEGER NOT NULL REFERENCES pages,
    count   INTEGER NOT NULL,
    dims    INTEGER NOT NULL,
    data    BLOB NOT NULL,                     -- count x dims 16-bit floats
    PRIMARY KEY (model, page_id)
);
CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    """Safe to share between threads: each gets its own connection."""

    def __init__(self, path: Path | str = DATABASE, create: bool = False) -> None:
        self.path = Path(path)
        if not create and not self.path.exists():
            raise FileNotFoundError(f"No database at {self.path}. Build it with: python -m rag.ingest")
        self._local = threading.local()
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        if not hasattr(self._local, "db"):
            self._local.db = sqlite3.connect(self.path)
            self._local.db.row_factory = sqlite3.Row
            self._local.db.execute("PRAGMA foreign_keys = ON")
        return self._local.db

    # Writing. Each call is saved completely or not at all.

    def add_document(self, doc_id: str, title: str) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO documents VALUES (?, ?)", (doc_id, title))

    def add_page(self, doc_id: str, page_number: int, text: str, width: int, height: int, picture: bytes) -> int:
        with self.db:
            page_id = self.db.execute("SELECT COALESCE(MAX(page_id) + 1, 0) FROM pages").fetchone()[0]
            self.db.execute("INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (page_id, doc_id, page_number, text, width, height, picture))
        return page_id

    def add_figures(self, page_id: int, figures: Sequence[dict]) -> None:
        """All figures of one page; an empty list records that the page has none."""
        with self.db:
            for number, f in enumerate(figures, 1):
                self.db.execute("INSERT INTO figures VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (f"{page_id}-{number}", page_id, f["kind"], *f["box"], f["title"], f["caption"],
                                 f["picture"]))
            self.db.execute("INSERT INTO figure_scans VALUES (?)", (page_id,))

    def add_vectors(self, model: str, vectors: dict[int, np.ndarray]) -> None:
        with self.db:
            for page_id, v in vectors.items():
                self.db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?, ?)",
                                (model, page_id, *v.shape, v.astype("<f2").tobytes()))

    def set_info(self, key: str, value: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO info VALUES (?, ?)", (key, value))

    # What is still to do

    def has_page(self, doc_id: str, page_number: int) -> bool:
        return self.db.execute("SELECT 1 FROM pages WHERE doc_id = ? AND page_number = ?",
                               (doc_id, page_number)).fetchone() is not None

    def pages_without_figures(self) -> list[int]:
        return self._ids("SELECT page_id FROM pages WHERE page_id NOT IN (SELECT page_id FROM figure_scans)")

    def pages_without_vectors(self, model: str) -> list[int]:
        return self._ids("SELECT page_id FROM pages WHERE page_id NOT IN "
                         "(SELECT page_id FROM vectors WHERE model = ?)", model)

    def _ids(self, query: str, *values: str) -> list[int]:
        return [row[0] for row in self.db.execute(query + " ORDER BY page_id", values)]

    # Reading

    def pages(self, page_ids: Iterable[int]) -> list[dict]:
        """Pages in the order asked for, each with its document's title and its figures, but no pictures."""
        out = []
        for page_id in page_ids:
            page = self.db.execute("SELECT page_id, title, page_number, text FROM pages JOIN documents USING (doc_id) "
                                   "WHERE page_id = ?", (page_id,)).fetchone()
            figures = self.db.execute("SELECT figure_id, kind, x1, y1, x2, y2, title, caption FROM figures "
                                      "WHERE page_id = ? ORDER BY rowid", (page_id,))
            out.append({**page, "figures": [dict(f) for f in figures]})
        return out

    def page_ids(self) -> dict[tuple[str, int], int]:
        """Page ids by document and page number."""
        return {(r[0], r[1]): r[2] for r in self.db.execute("SELECT doc_id, page_number, page_id FROM pages")}

    def page_picture(self, page_id: int) -> bytes | None:
        return self._picture("SELECT picture FROM pages WHERE page_id = ?", page_id)

    def figure_picture(self, figure_id: str) -> bytes | None:
        return self._picture("SELECT picture FROM figures WHERE figure_id = ?", figure_id)

    def _picture(self, query: str, key: int | str) -> bytes | None:
        row = self.db.execute(query, (key,)).fetchone()
        return row[0] if row else None

    def vectors(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        """Every vector of a model, and the page each one belongs to."""
        rows = self.db.execute("SELECT page_id, count, dims, data FROM vectors WHERE model = ? ORDER BY page_id",
                               (model,)).fetchall()
        if not rows:
            raise LookupError(f"The database has no vectors from {model}. Add them with: python -m rag.ingest")
        vectors = np.concatenate([np.frombuffer(r["data"], "<f2").reshape(r["count"], r["dims"]) for r in rows])
        return np.repeat([r["page_id"] for r in rows], [r["count"] for r in rows]), vectors.astype(np.float32)

    def summary(self) -> str:
        count = lambda table: self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: E731
        lines = [f"{self.path}: {self.path.stat().st_size / 1e6:,.0f} MB",
                 f"{count('documents')} documents, {count('pages')} pages, {count('figures')} figures"]
        lines += [f"{r[1]} pages, {r[2]:,} vectors from {r[0]}" for r in
                  self.db.execute("SELECT model, COUNT(*), SUM(count) FROM vectors GROUP BY model")]
        return "\n".join(lines)
