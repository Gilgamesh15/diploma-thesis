from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from src.generation import ends_with_stop, generate, prompt_ids


@dataclass(frozen=True)
class Diversity:
    """One raw-distribution sample per test prompt; distinct-n and entropy are computed from these later."""

    name: ClassVar[str] = "diversity"
    n_prompts: int = 1000  # P1000, part of the pre-registered endpoint
    max_new_tokens: int = 256
    seed: int = 42

    def run(
        self, model: PeftModel, tok: PreTrainedTokenizerBase, test: Dataset
    ) -> Iterator[dict[str, Any]]:
        for row in test.select(range(min(self.n_prompts, len(test)))):
            torch.manual_seed(self.seed)
            ids = generate(
                model,
                prompt_ids(tok, row),
                self.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
            )
            yield {
                "id": row["id"],
                "response": tok.decode(ids, skip_special_tokens=True),
                "n_tokens": len(ids),
                "finish_reason": "stop" if ends_with_stop(ids, model) else "length",
                "seed": self.seed,
            }
