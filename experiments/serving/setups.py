"""What gets compared. Each setup changes one thing against an earlier one."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rag.config import Model

PORT = 8100
PRICE = 2.24  # dollars an hour for one GPU server
USERS = (1, 8, 16, 24, 32, 48, 64, 96, 128)  # questions being answered at the same time
FIRST_WORD_LIMIT = 2.0  # seconds, for 95% of questions
TOKEN_LIMIT = 0.050  # seconds per word piece after the first, for 95% of questions

IMAGES = {"vllm": "vllm/vllm-openai:v0.35.0", "sglang": "lmsysorg/sglang:v1.0.1"}
STANDARD = Model("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
COMPRESSED = Model("Qwen/Qwen3-VL-8B-Instruct-FP8", "9cdc6310a8cb770ce18efaf4e9935334512aee45")


@dataclass(frozen=True)
class Setup:
    name: str
    changes: str
    engine: str = "vllm"
    model: Model = STANDARD
    side: int = 1024  # longest side of the page pictures
    same_order: bool = False  # the same pages always in the same order, whichever ranked first
    options: tuple[str, ...] = ()

    def server(self) -> list[str]:
        """The command run inside the engine's container.

        The length limit is needed because the model's own limit of 262,144 tokens does not fit in 48 GB. Our
        questions take about 3,500. Neither it nor reporting reused tokens makes answering faster.
        """
        # The downloaded files by path: the servers run offline and could not look a version up by name.
        folder = f"/models/hub/models--{self.model.name.replace('/', '--')}/snapshots/{self.model.revision}"
        if self.engine == "vllm":
            return ["vllm", "serve", folder, "--served-model-name", "rag",
                    "--host", "127.0.0.1", "--port", str(PORT), "--max-model-len", "8192",
                    "--limit-mm-per-prompt", '{"image": 3, "video": 0}', "--enable-prompt-tokens-details",
                    "--disable-uvicorn-access-log", *self.options]
        return ["python3", "-m", "sglang.launch_server", "--model-path", folder,
                "--served-model-name", "rag", "--host", "127.0.0.1", "--port", str(PORT),
                "--context-length", "8192", "--enable-metrics", "--enable-cache-report", *self.options]


DEFAULT = Setup("0-default", "Starting point: vLLM with default settings")
FP8 = replace(DEFAULT, name="1-compressed", changes="Compressed model (FP8)", model=COMPRESSED)
SMALLER = replace(FP8, name="2a-pictures-768", changes="+ page pictures at 3/4 size", side=768)
SMALLEST = replace(FP8, name="2b-pictures-512", changes="+ page pictures at half size", side=512)
ORDERED = replace(SMALLER, name="3-same-order", changes="+ same pages in the same order", same_order=True)
READ_8K = replace(ORDERED, name="4a-read-8192", changes="+ reads up to 8,192 tokens a step (default 2,048)",
                  options=("--max-num-batched-tokens", "8192"))
READ_16K = replace(ORDERED, name="4b-read-16384", changes="+ reads up to 16,384 tokens a step",
                   options=("--max-num-batched-tokens", "16384"))
SGLANG = replace(ORDERED, name="5-sglang", changes="Same as 3, on SGLang with its default settings", engine="sglang")
AGAIN = replace(DEFAULT, name="6-default-again", changes="Starting point repeated, to show normal variation")

SETUPS = (DEFAULT, FP8, SMALLER, SMALLEST, ORDERED, READ_8K, READ_16K, SGLANG, AGAIN)
