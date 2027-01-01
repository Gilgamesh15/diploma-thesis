from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import lm_eval
from datasets import Dataset
from lm_eval.models.huggingface import HFLM
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from src.data.base import CHAT_TEMPLATE_KWARGS


@dataclass(frozen=True)
class IFEval:
    """lm-eval's IFEval (541 prompts, greedy); brings its own prompts, so the test split is unused."""

    name: ClassVar[str] = "ifeval"

    def run(
        self,
        model: PeftModel,
        tok: PreTrainedTokenizerBase,
        test: Dataset,
        token_budget: int,
        ifeval_batch_size: int,
    ) -> Iterator[dict[str, Any]]:
        lm = HFLM(
            pretrained=model,
            tokenizer=tok,
            batch_size=ifeval_batch_size,
            chat_template_args=CHAT_TEMPLATE_KWARGS,
        )
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=["ifeval"],
            apply_chat_template=True,
            log_samples=True,
            gen_kwargs="temperature=0,do_sample=False",
        )
        for sample in results["samples"]["ifeval"]:
            yield {
                "id": sample["doc"]["key"],
                "response": sample["filtered_resps"][0],
                "prompt_level_strict": sample["prompt_level_strict_acc"],
                "inst_level_strict": sample["inst_level_strict_acc"],
                "prompt_level_loose": sample["prompt_level_loose_acc"],
                "inst_level_loose": sample["inst_level_loose_acc"],
            }
