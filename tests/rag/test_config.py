import pytest

from rag.config import EMBEDDING_MODELS, Model, chosen


def test_embedding_models_are_chosen_by_name(monkeypatch):
    assert chosen("X", "none") is None
    assert chosen("X", "edge-colbert") is EMBEDDING_MODELS["edge-colbert"]
    monkeypatch.setenv("X", "someone/model@abc")
    assert chosen("X", "none") == Model("someone/model", "abc")
    monkeypatch.setenv("X", "someone/model")
    with pytest.raises(ValueError, match="name@revision"):
        chosen("X", "none")
