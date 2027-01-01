import shutil
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import load_yaml
from src.data.base import PAD_TOKEN, Thread, to_prompt_completion
from src.data.registry import DATASETS
from src.data.synthetic import (
    pick,
    replace_answers,
    subsample,
    synthesis_batches,
    synthesize,
)
from src.data.utils import split
from src.eval.registry import EVALUATIONS
from src.train.train_lora import load_base, load_lora, save_lora, train_lora
from src.utils import (
    append_jsonl,
    drop_partial_line,
    first,
    free_gpu_memory,
    read_jsonl,
    write_jsonl,
)

RESULTS_DIR = Path("results")
# a recursion run continues from another run's generation 0, so both must have trained on the same rows
SHARED_WITH_GEN_0_RUN = (
    "model_id",
    "quantize",
    "dataset",
    "test_fraction",
    "split_seed",
    "train_size",
    "seed",
    "data_seed",
    "batch_size",
    "gradient_accumulation_steps",
    "generation_token_budget",
)


def main(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    run_dir = RESULTS_DIR / config_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    rows = DATASETS[cfg["dataset"]]().load()
    test_rows, train_rows = split(rows, cfg["test_fraction"], cfg["split_seed"])
    train_rows = first(train_rows, cfg["train_size"])
    test = Dataset.from_list(test_rows)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    tok.pad_token = PAD_TOKEN

    if "gen_0_run" in cfg:
        _check_gen_0_run(cfg)
    for k in range(1 if "gen_0_run" in cfg else 0, cfg["generations"] + 1):
        gen_dir = run_dir / f"gen_{k}"
        gen_dir.mkdir(exist_ok=True)
        answers = _synthetic_answers(k, train_rows, run_dir, tok, cfg)
        train = _training_threads(k, train_rows, answers, run_dir, cfg)
        _train_and_evaluate(train, test, gen_dir, tok, cfg)


def _adapter_dir(run_dir: Path, k: int, cfg: dict[str, Any]) -> Path:
    if k == 0 and "gen_0_run" in cfg:
        return RESULTS_DIR / cfg["gen_0_run"] / "gen_0" / "adapter"
    return run_dir / f"gen_{k}" / "adapter"


def _check_gen_0_run(cfg: dict[str, Any]) -> None:
    gen_0_run_dir = RESULTS_DIR / cfg["gen_0_run"]
    if not (gen_0_run_dir / "gen_0" / "adapter").exists():
        raise FileNotFoundError(
            f"{gen_0_run_dir}/gen_0/adapter is missing: run {cfg['gen_0_run']} first"
        )
    gen_0_cfg = load_yaml(gen_0_run_dir / "config.yaml")
    differing = [k for k in SHARED_WITH_GEN_0_RUN if gen_0_cfg.get(k) != cfg[k]]
    if differing:
        raise ValueError(f"{cfg['gen_0_run']} differs from this run in {differing}")


def _synthetic_answers(
    k: int,
    train_rows: list[Thread],
    run_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    path = run_dir / f"gen_{k}" / "synthetic.jsonl"
    if path.exists():
        return read_jsonl(path)

    # generation 0 swaps a fraction of the organic answers for the base model's; every later one learns only from its predecessor
    prompts = (
        pick(train_rows, cfg["synthetic_fraction"], cfg["subsample_seed"])
        if k == 0
        else train_rows
    )
    partial = path.with_name("synthetic.partial.jsonl")
    partial.touch()
    drop_partial_line(partial)
    done = read_jsonl(partial)
    batches = synthesis_batches(tok, prompts, cfg["generation_token_budget"])
    # the file holds the answers in batch order, not prompt order
    in_batch_order = [
        prompts[original_index]["id"]
        for batch in batches
        for original_index, _ in batch
    ]
    if [a["id"] for a in done] != in_batch_order[: len(done)]:
        raise ValueError(f"{partial} was written for other prompts; delete it")

    if len(done) < len(prompts):
        generator = (
            load_base(cfg["model_id"], cfg["quantize"])
            if k == 0
            else load_lora(_adapter_dir(run_dir, k - 1, cfg), cfg["quantize"])
        )
        append_jsonl(
            partial,
            synthesize(
                generator.eval(),
                tok,
                prompts,
                batches,
                cfg["seed"],
                start=len(done),
            ),
        )
    partial.rename(path)
    return read_jsonl(path)


def _training_threads(
    k: int,
    train_rows: list[Thread],
    answers: list[dict[str, Any]],
    run_dir: Path,
    cfg: dict[str, Any],
) -> list[Thread]:
    def answered(records: list[dict[str, Any]]) -> list[Thread]:
        return replace_answers(train_rows, {a["id"]: a["response"] for a in records})

    if k == 0 or cfg["regime"] == "replace":
        return answered(answers)
    # accumulate: the organic rows and every generation's answers so far, cut back to the organic size
    earlier = [
        read_jsonl(run_dir / f"gen_{j}" / "synthetic.jsonl") for j in range(1, k)
    ]
    pool = train_rows + [
        t for records in [*earlier, answers] for t in answered(records)
    ]
    return subsample(pool, len(train_rows), f"{cfg['subsample_seed']}-{k}")


def _train_and_evaluate(
    train: list[Thread],
    test: Dataset,
    gen_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> None:
    adapter = gen_dir / "adapter"
    if not adapter.exists():
        model = train_lora(
            Dataset.from_list([to_prompt_completion(t) for t in train]),
            cfg["seed"],
            cfg["data_seed"],
            gen_dir / "checkpoints",
            cfg["model_id"],
            cfg["quantize"],
            cfg["batch_size"],
            cfg["gradient_accumulation_steps"],
        )
        save_lora(model, adapter)
        # model stays referenced until this function returns, so it would sit on the GPU through every evaluation below
        del model
        free_gpu_memory()

    raw_dir = gen_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    pending = [n for n in cfg["evaluations"] if not (raw_dir / f"{n}.jsonl").exists()]
    if not pending:
        return
    lora = load_lora(adapter, cfg["quantize"]).eval()
    for name in pending:
        write_jsonl(
            raw_dir / f"{name}.jsonl",
            EVALUATIONS[name].run(
                lora,
                tok,
                test,
                cfg["generation_token_budget"],
                cfg["ifeval_batch_size"],
            ),
        )


# dataloader workers are spawned processes on macOS and re-import this file, so it must not run on import
if __name__ == "__main__":
    main(Path(sys.argv[1]))
