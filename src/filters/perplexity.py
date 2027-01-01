import math
from dataclasses import dataclass
from typing import Any, ClassVar

from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Thread
from src.eval.perplexity import answer_nll, answer_span
from src.train.train_lora import load_base
from src.utils import free_gpu_memory

KEEPS = ("lowest", "middle")


@dataclass(frozen=True)
class PerplexitySelection:
    """Ranks every candidate over the whole pool by the base model's perplexity of its answer, and keeps as many as there are prompts."""

    # "lowest" is Feng et al. 2025, section 6.2: "We use the generator to keep the data with the lowest perplexity";
    # "middle" is the design's own variant (../docs/experimental-design.md:124), since the lowest-perplexity answers are also the most typical
    keep: str
    name: ClassVar[str] = "perplexity"

    def __post_init__(self) -> None:
        if self.keep not in KEEPS:
            raise ValueError(f"keep must be one of {KEEPS}, got {self.keep!r}")

    def check(self, cfg: dict[str, Any]) -> None:
        # with one answer per prompt there is nothing to choose from, and every row is kept
        if cfg["candidates_per_prompt"] < 2:
            raise ValueError("perplexity selection needs candidates_per_prompt above 1")

    def run(
        self,
        rows: list[Thread],
        organic: list[Thread],
        k: int,
        tok: PreTrainedTokenizerBase,
        model_id: str,
        quantize: bool,
        seed: int,
    ) -> list[Thread]:
        n = len({row["id"] for row in rows})
        # the generator is unreferenced by now, but torch keeps its memory cached, and two models may not fit on the card
        free_gpu_memory()
        # the design scores with the base model (../docs/experimental-design.md:123); in a one-generation run it is also the generator, which Feng scores with
        model = load_base(model_id, quantize).eval()
        scores = [_perplexity(model, tok, row) for row in rows]
        del model
        free_gpu_memory()
        start = 0 if self.keep == "lowest" else (len(rows) - n) // 2
        return _by_perplexity(rows, scores)[start : start + n]


def _perplexity(
    model: PeftModel | PreTrainedModel, tok: PreTrainedTokenizerBase, thread: Thread
) -> float:
    """exp of the mean per-token NLL of the thread's final answer."""
    return math.exp(answer_nll(model, *answer_span(tok, thread)).mean().item())


def _by_perplexity(rows: list[Thread], scores: list[float]) -> list[Thread]:
    # the id breaks ties, so the ranking does not depend on the order the rows arrive in
    ranked = sorted(zip(scores, rows, strict=True), key=lambda p: (p[0], p[1]["id"]))
    return [row for _, row in ranked]
