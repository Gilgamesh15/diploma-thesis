from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from src.generation import ends_with_stop, generate, prompt_ids, token_batches


@dataclass(frozen=True)
class Diversity:
    """One raw-distribution sample per test prompt; distinct-n and entropy are computed from these later."""

    name: ClassVar[str] = "diversity"
    n_prompts: int = 1000  # P1000, part of the pre-registered endpoint
    max_new_tokens: int = 256
    seed: int = 42

    def run(
        self,
        model: PeftModel,
        tok: PreTrainedTokenizerBase,
        test: Dataset,
        token_budget: int,
        ifeval_batch_size: int,  # taken for the Evaluation protocol; only IFEval uses it
    ) -> Iterator[dict[str, Any]]:
        rows = list(test.select(range(min(self.n_prompts, len(test)))))
        prompts = [prompt_ids(tok, row) for row in rows]
        batches = token_batches(prompts, self.max_new_tokens, token_budget)
        prompt_batches = [[prompt for _, prompt in batch] for batch in batches]
        index_batches = [[i for i, _ in batch] for batch in batches]
        for k, (batch_prompts, batch_indices) in enumerate(
            zip(prompt_batches, index_batches, strict=True)
        ):
            torch.manual_seed(self.seed + k)
            answers = generate(
                model,
                tok,
                batch_prompts,
                self.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
            )
            for i, ids in zip(batch_indices, answers, strict=True):
                yield {
                    "id": rows[i]["id"],
                    "response": tok.decode(ids, skip_special_tokens=True),
                    "n_tokens": len(ids),
                    "finish_reason": "stop" if ends_with_stop(ids, model) else "length",
                    "seed": self.seed + k,
                }
