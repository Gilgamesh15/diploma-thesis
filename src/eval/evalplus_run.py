import json
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.sanitize import sanitize
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from src.data.base import CHAT_TEMPLATE_KWARGS
from src.generation import generate, token_batches
from src.utils import only, write_jsonl

# keyed by the dataset name evalplus.evaluate takes
_PROBLEMS: dict[str, Callable[[], dict[str, dict[str, Any]]]] = {
    "humaneval": get_human_eval_plus,
    "mbpp": get_mbpp_plus,
}


@dataclass(frozen=True)
class Evalplus:
    """HumanEval+ (164) or MBPP+ (378) problems, greedy pass@1; brings its own problems, so the test split is unused."""

    dataset: str
    # evalplus.codegen's default chat prompt, verbatim
    instruction_prefix: str = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
    response_prefix: str = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
    max_new_tokens: int = 512
    # the generated code is untrusted; evalplus's own harness only sets per-test timeouts, so it runs in a networkless container
    image: str = "ganler/evalplus:v0.3.1"

    @property
    def name(self) -> str:
        return f"{self.dataset}_plus"

    def run(
        self,
        model: PeftModel,
        tok: PreTrainedTokenizerBase,
        test: Dataset,
        token_budget: int,
        ifeval_batch_size: int,
    ) -> Iterator[dict[str, Any]]:
        problems = _PROBLEMS[self.dataset]()
        prompts = [
            _prompt_ids(
                tok, self.instruction_prefix, self.response_prefix, problem["prompt"]
            )
            for problem in problems.values()
        ]
        responses = dict(
            zip(
                problems,
                _solve_all(model, tok, prompts, token_budget, self.max_new_tokens),
                strict=True,
            )
        )
        solutions = {
            task_id: sanitize(responses[task_id], problem["entry_point"])
            for task_id, problem in problems.items()
        }
        statuses = _execute(self.image, self.dataset, solutions)
        for task_id in problems:
            yield {
                "id": task_id,
                "response": responses[task_id],
                "solution": solutions[task_id],
                "base_status": statuses[task_id]["base_status"],
                "plus_status": statuses[task_id]["plus_status"],
            }


def _solve_all(
    model: PeftModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[list[int]],
    budget: int,
    max_new_tokens: int,
) -> list[str]:
    """One answer per prompt, in the order of prompts."""
    batches = token_batches(prompts, max_new_tokens, budget)
    prompt_batches = [[prompt for _, prompt in batch] for batch in batches]
    index_batches = [[i for i, _ in batch] for batch in batches]
    answers = [""] * len(prompts)
    for batch_prompts, batch_indices in zip(prompt_batches, index_batches, strict=True):
        batch_answers = _solve(model, tok, batch_prompts, max_new_tokens)
        for i, answer in zip(batch_indices, batch_answers, strict=True):
            answers[i] = answer
    return answers


def _solve(
    model: PeftModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[list[int]],
    max_new_tokens: int,
) -> list[str]:
    answers = generate(model, tok, prompts, max_new_tokens, do_sample=False)
    return [tok.decode(ids, skip_special_tokens=True) for ids in answers]


def _prompt_ids(
    tok: PreTrainedTokenizerBase,
    instruction_prefix: str,
    response_prefix: str,
    problem_prompt: str,
) -> list[int]:
    text = tok.apply_chat_template(
        _messages(instruction_prefix, response_prefix, problem_prompt),
        tokenize=False,
        continue_final_message=True,
        **CHAT_TEMPLATE_KWARGS,
    )
    # the template trims message content, dropping the newline after the prefilled fence that evalplus keeps
    return tok.encode(text + "\n", add_special_tokens=False)


def _messages(
    instruction_prefix: str, response_prefix: str, problem_prompt: str
) -> list[dict[str, str]]:
    # same layout as evalplus.provider.utility.make_raw_chat_prompt, which prefills the answer's opening code fence
    return [
        {
            "role": "user",
            "content": f"{instruction_prefix}\n```\n{problem_prompt.strip()}\n```\n",
        },
        {"role": "assistant", "content": f"{response_prefix}\n```python\n"},
    ]


def _execute(
    image: str, dataset: str, solutions: dict[str, str]
) -> dict[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_jsonl(
            work / "samples.jsonl",
            ({"task_id": t, "solution": s} for t, s in solutions.items()),
        )
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--platform",
                "linux/amd64",  # the image is published for amd64 only
                "--network",
                "none",
                "-v",
                f"{work}:/app",
                image,
                "evalplus.evaluate",
                "--dataset",
                dataset,
                "--samples",
                "/app/samples.jsonl",
            ],
            check=True,
        )
        results = json.loads((work / "samples_eval_results.json").read_text())
    # one greedy sample per task, so each task has exactly one result
    return {
        task_id: only(task_results) for task_id, task_results in results["eval"].items()
    }
