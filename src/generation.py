from typing import Any

import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Thread
from src.utils import batches_while


def prompt_ids(tok: PreTrainedTokenizerBase, thread: Thread) -> list[int]:
    """The thread without its final answer, ending where the model starts answering."""
    return tok.apply_chat_template(
        thread["messages"][:-1],
        tokenize=True,
        add_generation_prompt=True,
        **thread["chat_template_kwargs"],
    )["input_ids"]


def token_batches(
    prompts: list[list[int]],
    max_new_tokens: int,
    budget: int,
    answers_per_prompt: int = 1,
) -> list[list[tuple[int, list[int]]]]:
    """(original index, prompt) pairs, shortest prompt first, in batches of at most budget tokens; a prompt over the budget alone gets a batch of its own."""
    indexed = list(enumerate(prompts))
    shortest_first = sorted(indexed, key=lambda pair: len(pair[1]))

    # a batch's state is (rows, width)
    def add(state: tuple[int, int], pair: tuple[int, list[int]]) -> tuple[int, int]:
        rows, _ = state
        _, prompt = pair
        # in ascending order the prompt being added is the batch's longest, so it sets the padded width
        return rows + 1, len(prompt) + max_new_tokens

    def fits(state: tuple[int, int]) -> bool:
        rows, width = state
        # every row keeps its KV cache until the batch's longest answer stops, so a row costs up to its padded prompt plus max_new_tokens
        # each of a prompt's answers is a row of its own in the KV cache
        return rows * answers_per_prompt * width <= budget

    return batches_while(shortest_first, (0, 0), add, fits)


def generate(
    model: PeftModel | PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[list[int]],
    max_new_tokens: int,
    **sampling: Any,
) -> list[list[int]]:
    """The ids the model appends to each prompt, up to and including the first stop id."""
    input_ids, attention_mask = _left_padded(prompts, tok.pad_token_id)
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.tensor(input_ids, device=model.device),
            attention_mask=torch.tensor(attention_mask, device=model.device),
            pad_token_id=tok.pad_token_id,
            max_new_tokens=max_new_tokens,
            **sampling,
        )
    return [_until_stop(row, model) for row in out[:, len(input_ids[0]) :].tolist()]


def _left_padded(
    prompts: list[list[int]], pad_id: int
) -> tuple[list[list[int]], list[list[int]]]:
    """The prompts padded to one width, and the attention mask that hides the padding."""
    width = max(len(p) for p in prompts)
    # a decoder-only model continues from the last position, so the padding goes on the left
    ids = [[pad_id] * (width - len(p)) + p for p in prompts]
    mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    return ids, mask


def _until_stop(ids: list[int], model: PeftModel | PreTrainedModel) -> list[int]:
    # a row that stopped early is filled with pad ids until the longest row in its batch stops
    stops = _stop_ids(model)
    end = next((i + 1 for i, t in enumerate(ids) if t in stops), len(ids))
    return ids[:end]


def ends_with_stop(ids: list[int], model: PeftModel | PreTrainedModel) -> bool:
    return bool(ids) and ids[-1] in _stop_ids(model)


def _stop_ids(model: PeftModel | PreTrainedModel) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, list) else {eos}
