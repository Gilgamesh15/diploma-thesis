from dataclasses import dataclass
from typing import Any, ClassVar

from transformers import PreTrainedTokenizerBase

from src.data.base import Thread
from src.data.synthetic import subsample


@dataclass(frozen=True)
class OrganicFloor:
    """Gives a share of the prompts their human answer back in place of the synthetic one."""

    fraction: float
    name: ClassVar[str] = "organic"

    def check(self, cfg: dict[str, Any]) -> None:
        # the floor swaps one synthetic answer per prompt; with several, the kept ones would multiply the training set
        if cfg["candidates_per_prompt"] != 1:
            raise ValueError("the organic floor needs candidates_per_prompt 1")

    def run(
        self,
        rows: list[Thread],
        organic: list[Thread],
        k: int,
        tok: PreTrainedTokenizerBase,
        model_id: str,
        quantize: bool,
        seed: int,
    ) -> list[Thread]:
        n = round(self.fraction * len(organic))
        # drawn anew in every generation, as Shumailov et al. do (arXiv 2305.17493, section 5.2)
        kept = {t["id"]: t for t in subsample(organic, n, f"{seed}-organic-{k}")}
        return [kept.get(row["id"], row) for row in rows]
