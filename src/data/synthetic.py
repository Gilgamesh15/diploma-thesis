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
    tok: PreTrainedTokenizerBase, threads: list[Thread], budget: int
) -> list[list[tuple[int, list[int]]]]:
    return token_batches([prompt_ids(tok, t) for t in threads], MAX_NEW_TOKENS, budget)


def synthesize(
    model: PeftModel | PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    threads: list[Thread],
    batches: list[list[tuple[int, list[int]]]],
    seed: int,
    start: int = 0,
) -> Iterator[list[dict[str, Any]]]:
    """One raw-distribution answer per thread, batch by batch from the one that begins at start, written for the thread's own prompt."""
    # each batch's seed depends only on its place in batches, so a run resumed on a batch boundary samples what an uninterrupted one would
    boundaries = list(accumulate((len(b) for b in batches), initial=0))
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
            temperature=1.0,
            top_p=1.0,
            top_k=0,
        )
        yield [
            {
                "id": threads[i]["id"],
                "response": tok.decode(ids, skip_special_tokens=True),
                "n_tokens": len(ids),
                "finish_reason": "stop" if ends_with_stop(ids, model) else "length",
                "seed": seed + k,
            }
            for i, ids in zip(index_batches[k], answers, strict=True)
        ]


def replace_answers(threads: list[Thread], answers: dict[str, str]) -> list[Thread]:
    return [
        _with_answer(t, answers[t["id"]]) if t["id"] in answers else t for t in threads
    ]


def _with_answer(thread: Thread, answer: str) -> Thread:
    *prompt, final = thread["messages"]
    return {**thread, "messages": [*prompt, {**final, "content": answer}]}
