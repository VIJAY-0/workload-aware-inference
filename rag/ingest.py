"""Build the database from nothing: download the documents, then add pages, figures and vectors.

Finished work is skipped, so it can be stopped and run again, and a new model only adds its own vectors.
Run: python -m rag.ingest
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from datetime import date
from typing import Callable, Iterator, Sequence

from PIL import Image

from .config import DATA, FIGURE_MODEL, PICTURE_MODEL, STORED_SIDE, TEXT_MODEL, Model
from .embed import Embedder, page_text
from .figures import FigureFinder, jpeg
from .store import Store

DATASET, REVISION = "vidore/vidore_v3_pharmaceuticals", "3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Page:
    doc_id: str
    number: int  # starts at 1
    text: str
    picture: Callable[[], Image.Image]  # opened only if the page is new


def dataset_file(name: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION, local_dir=DATA / "raw" / "pharma")


def fda_pages() -> Iterator[Page]:
    """The FDA collection. To add another source, write a function like this one."""
    import pyarrow.parquet as pq

    for part in range(2):
        file = pq.ParquetFile(dataset_file(f"corpus/test-0000{part}-of-00002.parquet"))
        for batch in file.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                data = row["image"]["bytes"]
                yield Page(row["doc_id"], int(row["page_number_in_doc"]) + 1, row["markdown"],
                           lambda data=data: Image.open(io.BytesIO(data)))


def add_pages(store: Store, pages: Iterator[Page]) -> None:
    added = 0
    for page in pages:
        if store.has_page(page.doc_id, page.number):
            continue
        image = page.picture().convert("RGB")
        image.thumbnail((STORED_SIDE, STORED_SIDE), Image.Resampling.LANCZOS)
        store.add_document(page.doc_id, page.doc_id.replace("_", " "))
        store.add_page(page.doc_id, page.number, page.text, *image.size, jpeg(image))
        added += 1
    log.info("%d pages added", added)


def in_batches(name: str, items: Sequence[int], size: int) -> Iterator[Sequence[int]]:
    start = time.time()
    for at in range(0, len(items), size):
        yield items[at : at + size]
        done = min(at + size, len(items))
        left = (time.time() - start) / done * (len(items) - done) / 60
        log.info("  %s: %d/%d pages, about %.0f min left", name, done, len(items), left)


def open_picture(store: Store, page_id: int) -> Image.Image:
    return Image.open(io.BytesIO(store.page_picture(page_id))).convert("RGB")


def add_figures(store: Store) -> None:
    todo = store.pages_without_figures()
    if not todo:
        return
    finder = FigureFinder()
    for page_ids in in_batches("figures", todo, 4):
        images = [open_picture(store, p) for p in page_ids]
        for page_id, image, found in zip(page_ids, images, finder.detect(images)):
            store.add_figures(page_id, finder.figures(image, found))


def add_vectors(store: Store, model: Model, kind: str) -> None:
    todo = store.pages_without_vectors(model.key)
    if not todo:
        return
    embedder = Embedder(model)
    for page_ids in in_batches(f"{kind} vectors", todo, 128 if kind == "text" else 8):
        if kind == "text":
            inputs = [page_text(p["title"], p["text"]) for p in store.pages(page_ids)]
        else:
            inputs = [open_picture(store, p) for p in page_ids]
        store.add_vectors(model.key, dict(zip(page_ids, embedder.pages(inputs, 16 if kind == "text" else 1))))


def build(store: Store) -> None:
    log.info("1. Download the documents and add their pages")
    add_pages(store, fda_pages())
    log.info("2. Find the charts, pictures and tables")
    add_figures(store)
    log.info("3. Text embeddings with %s", TEXT_MODEL.name)
    add_vectors(store, TEXT_MODEL, "text")
    log.info("4. Image embeddings with %s", PICTURE_MODEL.name if PICTURE_MODEL else "nothing: no model chosen")
    if PICTURE_MODEL:
        add_vectors(store, PICTURE_MODEL, "picture")
    for key, value in {"source": f"{DATASET}@{REVISION}", "figure model": FIGURE_MODEL.key,
                       "updated": date.today().isoformat()}.items():
        store.set_info(key, value)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = Store(create=True)
    build(store)
    print(store.summary())


if __name__ == "__main__":
    main()
