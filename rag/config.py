"""Every setting in one place. The ones that differ between machines can be set as environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATABASE = Path(os.environ.get("RAG_DATABASE", DATA / "rag.db"))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))  # where models are downloaded to


@dataclass(frozen=True)
class Model:
    name: str
    revision: str  # pinned, so a model can't change under us
    custom_code: bool = False  # the model comes with its own Python code, which has to be run to load it

    @property
    def key(self) -> str:
        """Labels this model's vectors in the database."""
        return f"{self.name}@{self.revision[:12]}"


# Finding pages
TEXT_MODEL = Model("mixedbread-ai/mxbai-edge-colbert-v0-32m", "bb13a29ec9b1e7edd4ba8f7a0776c48b55cbad66")
PICTURE_MODEL: Model | None = None  # chosen on the GPU; search uses text alone until then
PICTURE_WEIGHT = 1.0  # how much picture search counts, against 1 for text search
SEARCH_DEPTH = 50  # pages each kind of search returns

# Picking the best pages
RERANK_MODEL = Model("mixedbread-ai/mxbai-rerank-xsmall-v1", "b5c6e9da73abc3711f593f705371cdbe9e0fe422")
RERANK_FILE = "onnx/model_quantized.onnx"
CANDIDATES = 20  # pages the re-ranker reads
PAGES = 3  # pages the answer model looks at

# Answering: any server with the OpenAI chat API, such as Ollama, vLLM or SGLang
ANSWER_URL = os.environ.get("RAG_URL", "http://localhost:11434/v1")
ANSWER_MODEL = os.environ.get("RAG_MODEL", "qwen3-vl:2b-instruct-q4_K_M")
ANSWER_KEY = os.environ.get("RAG_KEY", "none")
ANSWER_TOKENS = 300
ANSWER_TIMEOUT = 900  # seconds
PICTURE_SIDE = 1024  # longest side of the page pictures sent to the answer model, in pixels

# Adding documents
FIGURE_MODEL = Model("docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8")
STORED_SIDE = 2048  # longest side of the page pictures kept in the database, in pixels
