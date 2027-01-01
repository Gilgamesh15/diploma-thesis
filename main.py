import re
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
    answered_threads,
    pick,
    replace_answers,
    subsample,
    synthesis_batches,
    synthesize,
)
from src.data.utils import split
from src.eval.registry import EVALUATIONS
from src.filters.base import DatasetFilter
from src.filters.registry import build_filter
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
# the generation settings a config name carries, as scripts/utils.py get_sampled_config_name writes them
GENERATION_TAGS = re.compile(r"-t[^-]+-p[^-]+-c\d+")
# a recursion run continues from another run's generation 0, so both must have trained on the same rows; generation settings
# are left out, since generation 0 synthesizes nothing and each recursion generates with its own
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
)


def main(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    run_dir = RESULTS_DIR / config_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    rows = DATASETS[cfg["dataset"]]().load()
    filters = [build_filter(spec) for spec in cfg["filters"]]
    test_rows, train_rows = split(rows, cfg["test_fraction"], cfg["split_seed"])
    train_rows = first(train_rows, cfg["train_size"])
    test = Dataset.from_list(test_rows)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    tok.pad_token = PAD_TOKEN

    if "gen_0_run" in cfg:
        _check_gen_0_run(cfg)
    if filters:
        _check_filtered_regime(cfg)
        for f in filters:
            f.check(cfg)
    else:
        _check_unfiltered_candidates(cfg)
    for k in range(1 if "gen_0_run" in cfg else 0, cfg["generations"] + 1):
        gen_dir = run_dir / f"gen_{k}"
        gen_dir.mkdir(exist_ok=True)
        answers = _synthetic_answers(k, train_rows, run_dir, tok, cfg)
        train = _training_threads(k, train_rows, answers, filters, run_dir, tok, cfg)
        _train_and_evaluate(train, test, gen_dir, tok, cfg)


def _adapter_dir(run_dir: Path, k: int, cfg: dict[str, Any]) -> Path:
    if k == 0 and "gen_0_run" in cfg:
        return _gen_0_run_dir(cfg) / "gen_0" / "adapter"
    return run_dir / f"gen_{k}" / "adapter"


def _without_generation_tags(name: str) -> str:
    return GENERATION_TAGS.sub("", name)


def _with_generation_tags(name: str, cfg: dict[str, Any]) -> str:
    return (
        f"{name}-t{cfg['temperature']}-p{cfg['top_p']}-c{cfg['candidates_per_prompt']}"
    )


def _gen_0_run_dir(cfg: dict[str, Any]) -> Path:
    """The results folder of the f0 run gen_0_run names, whatever generation settings its name carries."""
    # an f0 run synthesizes nothing, so its generation settings cannot matter to the recursions on it
    # the folder with this run's own generation settings wins, so f0 runs at other settings beside it are not ambiguous
    exact = RESULTS_DIR / _with_generation_tags(cfg["gen_0_run"], cfg)
    if exact.exists():
        return exact
    matches = [
        d
        for d in RESULTS_DIR.iterdir()
        if _without_generation_tags(d.name) == cfg["gen_0_run"]
    ]
    if not matches:
        raise FileNotFoundError(
            f"no results folder for {cfg['gen_0_run']}: run it first"
        )
    if len(matches) > 1:
        raise ValueError(
            f"{cfg['gen_0_run']} matches {sorted(d.name for d in matches)}; "
            f"rename the one to use to {exact.name}"
        )
    return matches[0]


def _check_gen_0_run(cfg: dict[str, Any]) -> None:
    gen_0_run_dir = _gen_0_run_dir(cfg)
    if not (gen_0_run_dir / "gen_0" / "adapter").exists():
        raise FileNotFoundError(
            f"{gen_0_run_dir}/gen_0/adapter is missing: run {cfg['gen_0_run']} first"
        )
    gen_0_cfg = load_yaml(gen_0_run_dir / "config.yaml")
    differing = [k for k in SHARED_WITH_GEN_0_RUN if gen_0_cfg.get(k) != cfg[k]]
    if differing:
        raise ValueError(f"{cfg['gen_0_run']} differs from this run in {differing}")


def _check_unfiltered_candidates(cfg: dict[str, Any]) -> None:
    # without a filter to choose among them, all but one answer per prompt would be dropped
    if cfg["candidates_per_prompt"] > 1:
        raise ValueError("candidates_per_prompt above 1 needs a filter")


def _check_filtered_regime(cfg: dict[str, Any]) -> None:
    if cfg["generations"] > 0 and cfg["regime"] != "replace":
        raise ValueError("filters run only in one-generation and replace runs")


def _prompts(k: int, train_rows: list[Thread], cfg: dict[str, Any]) -> list[Thread]:
    """The prompts generation k synthesizes answers for."""
    # generation 0 swaps a fraction of the organic answers for the base model's; every later one learns only from its predecessor
    return (
        pick(train_rows, cfg["synthetic_fraction"], cfg["subsample_seed"])
        if k == 0
        else train_rows
    )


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

    prompts = _prompts(k, train_rows, cfg)
    candidates_per_prompt = cfg["candidates_per_prompt"]
    partial = path.with_name("synthetic.partial.jsonl")
    partial.touch()
    drop_partial_line(partial)
    done = read_jsonl(partial)
    batches = synthesis_batches(
        tok, prompts, cfg["generation_token_budget"], candidates_per_prompt
    )
    # the file holds the answers in batch order, not prompt order, with each prompt's answers together
    in_batch_order = [
        prompts[original_index]["id"]
        for batch in batches
        for original_index, _ in batch
        for _ in range(candidates_per_prompt)
    ]
    if [a["id"] for a in done] != in_batch_order[: len(done)]:
        raise ValueError(f"{partial} was written for other prompts; delete it")

    if len(done) < len(prompts) * candidates_per_prompt:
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
                cfg["temperature"],
                cfg["top_p"],
                candidates_per_prompt,
                start=len(done),
            ),
        )
    partial.rename(path)
    return read_jsonl(path)


def _filtered_rows(
    k: int,
    answers: list[dict[str, Any]],
    train_rows: list[Thread],
    filters: list[DatasetFilter],
    gen_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> list[Thread]:
    """Generation k's synthetic threads after every filter of the run, in the config's order."""
    path = gen_dir / "filtered.jsonl"
    if path.exists():
        return read_jsonl(path)
    rows = answered_threads(train_rows, answers)
    synthesized = _prompts(k, train_rows, cfg)
    for f in filters:
        rows = f.run(
            rows,
            synthesized,
            k,
            tok,
            cfg["model_id"],
            cfg["quantize"],
            cfg["subsample_seed"],
        )
    write_jsonl(path, rows)
    return rows


def _in_place(
    train_rows: list[Thread], synthesized_ids: set[str], rows: list[Thread]
) -> list[Thread]:
    """train_rows in order, each synthesized prompt replaced by every row for it."""
    # a filter may keep several answers for a prompt or none, so rows cannot replace the organic answers one to one
    by_id: dict[str, list[Thread]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    return [
        r
        for t in train_rows
        for r in (by_id.get(t["id"], []) if t["id"] in synthesized_ids else [t])
    ]


def _training_threads(
    k: int,
    train_rows: list[Thread],
    answers: list[dict[str, Any]],
    filters: list[DatasetFilter],
    run_dir: Path,
    tok: PreTrainedTokenizerBase,
    cfg: dict[str, Any],
) -> list[Thread]:
    if filters:
        synthesized = {t["id"] for t in _prompts(k, train_rows, cfg)}
        rows = _filtered_rows(
            k, answers, train_rows, filters, run_dir / f"gen_{k}", tok, cfg
        )
        return _in_place(train_rows, synthesized, rows)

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
