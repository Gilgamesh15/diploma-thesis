from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Message, Thread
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
        token_budget: int,
        ifeval_batch_size: int,
    ) -> Iterator[dict[str, Any]]:
        for row in test:
            full_ids, start = answer_span(tok, row)
            yield _record(
                row["id"], full_ids[start:], answer_nll(model, full_ids, start)
            )


def answer_span(tok: PreTrainedTokenizerBase, thread: Thread) -> tuple[list[int], int]:
    """The thread's token ids and the index its final answer starts at."""
    kwargs = thread["chat_template_kwargs"]
    prompt_ids = _token_ids(
        tok, thread["messages"][:-1], kwargs, add_generation_prompt=True
    )
    full_ids = _token_ids(tok, thread["messages"], kwargs, add_generation_prompt=False)
    return full_ids, _answer_start(prompt_ids, full_ids)


def answer_nll(
    model: PeftModel | PreTrainedModel, full_ids: list[int], start: int
) -> torch.Tensor:
    """Per-token NLL of the answer that starts at start."""
    # logits at position i predict token i + 1, so the answer's first token is predicted from the prompt's last
    return _nll(_logits(model, full_ids)[start - 1 : -1], full_ids[start:])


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


def _logits(model: PeftModel | PreTrainedModel, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device=model.device)).logits[0]


def _nll(logits: torch.Tensor, targets: list[int]) -> torch.Tensor:
    return F.cross_entropy(
        logits.float(), torch.tensor(targets, device=logits.device), reduction="none"
    )


def _record(id: str, token_ids: list[int], nll: torch.Tensor) -> dict[str, Any]:
    return {"id": id, "token_ids": token_ids, "nll": nll.tolist()}
