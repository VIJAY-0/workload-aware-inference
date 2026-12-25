"""Turn page text, page pictures and questions into vectors.

A page gets one vector per word piece or picture patch, not one for the whole page. A question matches a page
when each of its words finds a close vector there.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

from .config import Model


class Embedder:
    def __init__(self, model: Model) -> None:
        from sentence_transformers import MultiVectorEncoder

        self.model = MultiVectorEncoder(model.name, revision=model.revision, trust_remote_code=model.custom_code)

    def question(self, text: str) -> np.ndarray:
        return self.model.encode_query([text], convert_to_numpy=True, show_progress_bar=False)[0]

    def pages(self, inputs: Sequence[str] | Sequence[Image.Image], batch: int) -> list[np.ndarray]:
        return self.model.encode_document(list(inputs), batch_size=batch, convert_to_numpy=True,
                                          show_progress_bar=False)


def page_text(title: str, text: str) -> str:
    """What a page's text is searched by. Slides rarely repeat what the talk is about, so the title goes first."""
    return f"{title}\n{text}"
