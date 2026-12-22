import random
from collections.abc import Iterator
from typing import Any

import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.base import Thread
from src.generation import ends_with_stop, generate, prompt_ids


def pick(threads: list[Thread], fraction: float, seed: int) -> list[Thread]:
    """The threads whose answers get replaced; for one seed, a smaller fraction picks a subset of a larger one."""
    shuffled = sorted(threads, key=lambda t: t["id"])
    random.Random(seed).shuffle(shuffled)
    return shuffled[: round(fraction * len(threads))]


def subsample(threads: list[Thread], n: int, seed: str) -> list[Thread]:
    return random.Random(seed).sample(threads, n)


def synthesize(
    model: PeftModel | PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    threads: list[Thread],
    seed: int,
    start: int = 0,
    max_new_tokens: int = 1024,
) -> Iterator[dict[str, Any]]:
    """One raw-distribution answer per thread from start on, written for the thread's own prompt."""
    # each answer's seed depends only on its index, so a resumed run samples what an uninterrupted one would
    for i, thread in enumerate(threads[start:], start):
        torch.manual_seed(seed + i)
        ids = generate(
            model,
            prompt_ids(tok, thread),
            max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
        )
        yield {
            "id": thread["id"],
            "response": tok.decode(ids, skip_special_tokens=True),
            "n_tokens": len(ids),
            "finish_reason": "stop" if ends_with_stop(ids, model) else "length",
            "seed": seed + i,
        }


def replace_answers(threads: list[Thread], answers: dict[str, str]) -> list[Thread]:
    return [
        _with_answer(t, answers[t["id"]]) if t["id"] in answers else t for t in threads
    ]


def _with_answer(thread: Thread, answer: str) -> Thread:
    *prompt, final = thread["messages"]
    return {**thread, "messages": [*prompt, {**final, "content": answer}]}
