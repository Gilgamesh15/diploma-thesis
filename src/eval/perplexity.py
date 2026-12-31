from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from src.data.base import Message
from src.utils import starts_with


@dataclass(frozen=True)
class Perplexity:
    """Per-token NLL of the human answers in the test split (only the final assistant turn is scored)."""

    name: ClassVar[str] = "perplexity"

    def run(
        self,
        model: PeftModel,
        tok: PreTrainedTokenizerBase,
        test: Dataset,
        batch_size: int,  # taken for the Evaluation protocol; scoring generates nothing
    ) -> Iterator[dict[str, Any]]:
        for row in test:
            kwargs = row["chat_template_kwargs"]
            prompt_ids = _token_ids(
                tok, row["messages"][:-1], kwargs, add_generation_prompt=True
            )
            full_ids = _token_ids(
                tok, row["messages"], kwargs, add_generation_prompt=False
            )
            start = _answer_start(prompt_ids, full_ids)
            # logits at position i predict token i + 1, so the answer's first token is predicted from the prompt's last
            nll = _nll(_logits(model, full_ids)[start - 1 : -1], full_ids[start:])
            yield _record(row["id"], full_ids[start:], nll)


def _token_ids(
    tok: PreTrainedTokenizerBase,
    messages: list[Message],
    template_kwargs: dict[str, str],
    add_generation_prompt: bool,
) -> list[int]:
    return tok.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        **template_kwargs,
    )["input_ids"]


def _answer_start(prompt_ids: list[int], full_ids: list[int]) -> int:
    # the answer starts at len(prompt_ids) only if the prompt is a prefix of the thread
    if not starts_with(full_ids, prompt_ids):
        raise ValueError("the tokenized prompt is not a prefix of the tokenized thread")
    return len(prompt_ids)


def _logits(model: PeftModel, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device=model.device)).logits[0]


def _nll(logits: torch.Tensor, targets: list[int]) -> torch.Tensor:
    return F.cross_entropy(
        logits.float(), torch.tensor(targets, device=logits.device), reduction="none"
    )


def _record(id: str, token_ids: list[int], nll: torch.Tensor) -> dict[str, Any]:
    return {"id": id, "token_ids": token_ids, "nll": nll.tolist()}
