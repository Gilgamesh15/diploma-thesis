import random
from collections.abc import Iterator
from itertools import accumulate
from typing import Any

import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Thread
from src.generation import (
    ends_with_stop,
    generate,
    prompt_ids,
    token_batches,
)

MAX_NEW_TOKENS = 1024


def pick(threads: list[Thread], fraction: float, seed: int) -> list[Thread]:
    """The threads whose answers get replaced; for one seed, a smaller fraction picks a subset of a larger one."""
    shuffled = sorted(threads, key=lambda t: t["id"])
    random.Random(seed).shuffle(shuffled)
    return shuffled[: round(fraction * len(threads))]


def subsample(threads: list[Thread], n: int, seed: str) -> list[Thread]:
    return random.Random(seed).sample(threads, n)


def synthesis_batches(
    tok: PreTrainedTokenizerBase,
    threads: list[Thread],
    budget: int,
    candidates_per_prompt: int,
) -> list[list[tuple[int, list[int]]]]:
    return token_batches(
        [prompt_ids(tok, t) for t in threads],
        MAX_NEW_TOKENS,
        budget,
        candidates_per_prompt,
    )


def synthesize(
    model: PeftModel | PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    threads: list[Thread],
    batches: list[list[tuple[int, list[int]]]],
    seed: int,
    temperature: float,
    top_p: float,
    candidates_per_prompt: int,
    start: int = 0,
) -> Iterator[list[dict[str, Any]]]:
    """candidates_per_prompt answers per thread, each written for the thread's own prompt and sampled at the given temperature and top_p; batch by batch, from the batch whose first record is number start."""
    # each batch's seed depends only on its place in batches, so a run resumed on a batch boundary samples what an uninterrupted one would
    boundaries = list(
        accumulate((len(b) * candidates_per_prompt for b in batches), initial=0)
    )
    if start not in boundaries:
        raise ValueError(f"start must be on a batch boundary, got {start}")
    prompt_batches = [[prompt for _, prompt in batch] for batch in batches]
    index_batches = [[i for i, _ in batch] for batch in batches]
    for k in range(boundaries.index(start), len(batches)):
        torch.manual_seed(seed + k)
        answers = generate(
            model,
            tok,
            prompt_batches[k],
            MAX_NEW_TOKENS,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            num_return_sequences=candidates_per_prompt,
        )
        yield [
            {
                "id": threads[i]["id"],
                "response": tok.decode(ids, skip_special_tokens=True),
                "n_tokens": len(ids),
                "finish_reason": "stop" if ends_with_stop(ids, model) else "length",
                "seed": seed + k,
                "candidate": candidate,
            }
            # generate returns a prompt's answers next to each other
            for (i, candidate), ids in zip(
                _each_answer(index_batches[k], candidates_per_prompt),
                answers,
                strict=True,
            )
        ]


def _each_answer(
    indices: list[int], candidates_per_prompt: int
) -> list[tuple[int, int]]:
    """(thread index, candidate) for every answer of a batch, in the order generate returns them."""
    return [(i, c) for i in indices for c in range(candidates_per_prompt)]


def answered_threads(
    threads: list[Thread], records: list[dict[str, Any]]
) -> list[Thread]:
    """One thread per record, in record order: the record's prompt with the record's answer."""
    by_id = {t["id"]: t for t in threads}
    return [_with_answer(by_id[r["id"]], r["response"]) for r in records]


def replace_answers(threads: list[Thread], answers: dict[str, str]) -> list[Thread]:
    return [
        _with_answer(t, answers[t["id"]]) if t["id"] in answers else t for t in threads
    ]


def _with_answer(thread: Thread, answer: str) -> Thread:
    *prompt, final = thread["messages"]
    return {**thread, "messages": [*prompt, {**final, "content": answer}]}
