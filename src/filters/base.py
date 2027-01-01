from typing import Any, ClassVar, Protocol

from transformers import PreTrainedTokenizerBase

from src.data.base import Thread


class DatasetFilter(Protocol):
    """Custom logic on one generation's synthetic rows before they are trained on."""

    name: ClassVar[str]

    def check(self, cfg: dict[str, Any]) -> None:
        """Raises if the run's config cannot give this filter what it needs; called before any GPU work."""
        ...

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
        """rows: generation k's synthetic threads, every candidate included; organic: the human-written threads of the prompts the rows answer. Returns the threads that take the synthesized prompts' place."""
        ...
