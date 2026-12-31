import random


def split[T](items: list[T], fraction: float, seed: int) -> tuple[list[T], list[T]]:
    shuffled = items.copy()
    random.Random(seed).shuffle(shuffled)
    cut = round(len(shuffled) * fraction)
    return shuffled[:cut], shuffled[cut:]
