"""Pick the best pages by reading the question and each page's text together."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import RERANK_FILE, RERANK_MODEL


class Reranker:
    def __init__(self, longest: int = 512) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def file(name: str) -> str:
            return hf_hub_download(RERANK_MODEL.name, name, revision=RERANK_MODEL.revision)

        self.tokenizer = Tokenizer.from_file(file("tokenizer.json"))
        self.tokenizer.enable_truncation(longest, strategy="only_second")
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(file(RERANK_FILE), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def scores(self, question: str, texts: Sequence[str], batch: int = 8) -> np.ndarray:
        """Higher is better. Texts of similar length go together, to waste less time on padding."""
        out = np.empty(len(texts))
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(texts), batch):
            rows = by_length[start : start + batch]
            encoded = self.tokenizer.encode_batch([(question, texts[i]) for i in rows])
            feed = {"input_ids": np.array([e.ids for e in encoded]),
                    "attention_mask": np.array([e.attention_mask for e in encoded]),
                    "token_type_ids": np.array([e.type_ids for e in encoded])}
            out[rows] = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][:, 0]
        return out
