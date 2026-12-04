import itertools
import random
from collections.abc import Callable, Hashable, Iterator


def group_by[T, K: Hashable](items: list[T], key: Callable[[T], K]) -> dict[K, list[T]]:
    groups: dict[K, list[T]] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return groups


def split[T](items: list[T], fraction: float, seed: int) -> tuple[list[T], list[T]]:
    shuffled = items.copy()
    random.Random(seed).shuffle(shuffled)
    cut = round(len(shuffled) * fraction)
    return shuffled[:cut], shuffled[cut:]


def walk[T](start: T, step: Callable[[T], T | None]) -> Iterator[T]:
    node: T | None = start
    while node is not None:
        yield node
        node = step(node)


def flatten[K: Hashable, T](groups: dict[K, list[T]]) -> list[T]:
    return list(itertools.chain.from_iterable(groups.values()))
