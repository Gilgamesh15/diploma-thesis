from collections.abc import Iterator
from typing import Any, Protocol

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase


class Evaluation(Protocol):
    """One measurement of a trained LoRA; yields one raw record per test item, never a summary."""

    @property
    def name(self) -> str: ...

    def run(
        self,
        model: PeftModel,
        tok: PreTrainedTokenizerBase,
        test: Dataset,
        batch_size: int,
    ) -> Iterator[dict[str, Any]]:
        """batch_size is the number of prompts per model.generate call."""
        ...
