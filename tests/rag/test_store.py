import threading

import numpy as np
import pytest

from rag.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "rag.db", create=True)
    store.add_document("deck", "Deck")
    for number in (1, 2):
        store.add_page("deck", number, f"text {number}", 20, 10, b"page%d" % number)
    return store


FIGURE = {"kind": "table", "box": (0.1, 0.2, 0.3, 0.4), "title": "T", "caption": "", "picture": b"figure"}


def test_pages_come_back_in_the_order_asked_for(store):
    store.add_figures(1, [FIGURE, FIGURE])
    second, first = store.pages([1, 0])
    assert (second["title"], second["page_number"], second["text"]) == ("Deck", 2, "text 2")
    assert [f["figure_id"] for f in second["figures"]] == ["1-1", "1-2"] and first["figures"] == []
    assert store.page_picture(1) == b"page2" and store.figure_picture("1-2") == b"figure"
    assert store.page_picture(99) is None and store.figure_picture("9-9") is None


def test_unfinished_work_is_tracked(store):
    assert store.has_page("deck", 2) and not store.has_page("deck", 3)
    store.add_figures(0, [])  # looked at, has none
    assert store.pages_without_figures() == [1]
    store.add_vectors("a", {0: np.ones((3, 4))})
    assert store.pages_without_vectors("a") == [1] and store.pages_without_vectors("b") == [0, 1]


def test_vectors_survive_and_models_stay_apart(store):
    one, two = np.array([[0.5, 0.25]]), np.array([[1, 0], [0, 1]])
    store.add_vectors("a", {1: two, 0: one})
    store.add_vectors("b", {0: two})
    page_of, vectors = store.vectors("a")
    assert page_of.tolist() == [0, 1, 1] and vectors.tolist() == [[0.5, 0.25], [1, 0], [0, 1]]
    with pytest.raises(LookupError, match="no vectors from c"):
        store.vectors("c")


def test_a_failed_write_leaves_nothing_behind(store):
    with pytest.raises(Exception):
        store.add_figures(0, [FIGURE, {**FIGURE, "kind": "logo"}])
    assert store.pages([0])[0]["figures"] == [] and store.pages_without_figures() == [0, 1]


def test_missing_database_is_not_created(tmp_path):
    with pytest.raises(FileNotFoundError, match="rag.ingest"):
        Store(tmp_path / "none.db")
    assert not (tmp_path / "none.db").exists()


def test_works_from_other_threads(store):
    seen = []
    thread = threading.Thread(target=lambda: seen.append(store.page_picture(0)))
    thread.start()
    thread.join()
    assert seen == [b"page1"]
