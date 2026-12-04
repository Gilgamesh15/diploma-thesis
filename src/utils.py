import functools
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def pipe(*fns: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda x: functools.reduce(lambda acc, f: f(acc), fns, x)


def first[T](items: list[T], n: int = 1) -> list[T]:
    return items[:n]


def only[T](items: list[T]) -> T | None:
    if len(items) > 1:
        raise ValueError(f"expected at most one item, got {len(items)}")
    return items[0] if items else None


def none_on[**P, R](
    *errors: type[Exception],
) -> Callable[[Callable[P, R]], Callable[P, R | None]]:
    def wrap(fn: Callable[P, R]) -> Callable[P, R | None]:
        def safe(*args: P.args, **kwargs: P.kwargs) -> R | None:
            try:
                return fn(*args, **kwargs)
            except errors:
                return None

        return safe

    return wrap


def starts_with[T](items: list[T], prefix: list[T]) -> bool:
    return items[: len(prefix)] == prefix


def rstrip[T](items: list[T], pred: Callable[[T], bool]) -> list[T]:
    end = len(items)
    while end and pred(items[end - 1]):
        end -= 1
    return items[:end]
