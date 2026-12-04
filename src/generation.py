from typing import Any

import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Thread


def prompt_ids(tok: PreTrainedTokenizerBase, thread: Thread) -> list[int]:
    """The thread without its final answer, ending where the model starts answering."""
    return tok.apply_chat_template(
        thread["messages"][:-1],
        tokenize=True,
        add_generation_prompt=True,
        **thread["chat_template_kwargs"],
    )["input_ids"]


def generate(
    model: PeftModel | PreTrainedModel,
    prompt_ids: list[int],
    max_new_tokens: int,
    **sampling: Any,
) -> list[int]:
    """The ids the model appends to the prompt."""
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.tensor([prompt_ids], device=model.device),
            max_new_tokens=max_new_tokens,
            **sampling,
        )
    return out[0, len(prompt_ids) :].tolist()


def ends_with_stop(ids: list[int], model: PeftModel | PreTrainedModel) -> bool:
    return bool(ids) and ids[-1] in _stop_ids(model)


def _stop_ids(model: PeftModel | PreTrainedModel) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, list) else {eos}
