import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from src.config import load_yaml
from src.data.base import Thread
from src.data.registry import DATASETS
from src.data.synthetic import pick, replace_answers, synthesize
from src.data.utils import split
from src.eval.registry import EVALUATIONS
from src.train.train_lora import load_lora, save_lora, train_lora
from src.utils import device, first, write_jsonl


def main(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    run_dir = Path("results") / config_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    rows = DATASETS[cfg["dataset"]]().load()
    test_rows, train_rows = split(rows, cfg["test_fraction"], cfg["split_seed"])
    if "train_limit" in cfg:
        train_rows = first(train_rows, cfg["train_limit"])
    test = Dataset.from_list(test_rows)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])

    for k in range(cfg["generations"] + 1):
        gen_dir = run_dir / f"gen_{k}"
        gen_dir.mkdir(exist_ok=True)
        answers = _synthetic_answers(k, train_rows, run_dir, tok, cfg)
        write_jsonl(gen_dir / "synthetic.jsonl", answers)
        train = replace_answers(train_rows, {a["id"]: a["response"] for a in answers})
        _train_and_evaluate(Dataset.from_list(train), test, gen_dir, tok, cfg)


def _synthetic_answers(
    k: int,
    train_rows: list[Thread],
    run_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    # generation 0 swaps a fraction of the organic answers for the base model's; every later one learns only from its predecessor
    if k == 0:
        prompts = pick(train_rows, cfg["synthetic_fraction"], cfg["data_seed"])
        if not prompts:
            return []
        generator = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], dtype=torch.bfloat16
        )
    else:
        prompts = train_rows
        generator = load_lora(run_dir / f"gen_{k - 1}" / "adapter")
    return list(synthesize(generator.to(device()).eval(), tok, prompts, cfg["seed"]))


def _train_and_evaluate(
    train: Dataset,
    test: Dataset,
    gen_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> None:
    model = train_lora(
        train,
        cfg["seed"],
        cfg["data_seed"],
        gen_dir / "checkpoints",
        cfg["model_id"],
        cfg["quantize"],
    )
    adapter_dir = gen_dir / "adapter"
    save_lora(model, adapter_dir)

    lora = load_lora(adapter_dir).to(device()).eval()
    raw_dir = gen_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    for name in cfg["evaluations"]:
        write_jsonl(raw_dir / f"{name}.jsonl", EVALUATIONS[name].run(lora, tok, test))


# dataloader workers are spawned processes on macOS and re-import this file, so it must not run on import
if __name__ == "__main__":
    main(Path(sys.argv[1]))
