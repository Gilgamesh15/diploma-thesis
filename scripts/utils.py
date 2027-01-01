from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

type Config = dict[str, Any]

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
# only the generated configs live here; the custom runs sit next to it and are never touched
BIN_DIR = CONFIGS_DIR / ".bin"


class Task(StrEnum):
    GENERAL = "general"
    CODE = "code"


class Regime(StrEnum):
    # each generation trains only on its predecessor's answers
    REPLACE = "replace"
    # each generation trains on the organic rows and all answers so far, subsampled to the organic size
    ACCUMULATE = "accumulate"


# every setting comes from the sourced .env; its flag overrides it
ModelId = Annotated[
    str, typer.Option(envvar="MODEL_ID", help="Hugging Face id of the base model")
]
Quantize = Annotated[
    bool,
    typer.Option(
        "--quantize/--no-quantize",
        envvar="QUANTIZE",
        help="load the base model in 4-bit NF4",
    ),
]
TestFraction = Annotated[
    float, typer.Option(envvar="TEST_FRACTION", help="share of the data held out")
]
SplitSeed = Annotated[
    int, typer.Option(envvar="SPLIT_SEED", help="seed of the train/test split")
]
TrainSize = Annotated[
    int,
    typer.Option(
        envvar="TRAIN_SIZE", min=1, help="most training rows any one adapter gets"
    ),
]
BatchSize = Annotated[
    int,
    typer.Option(envvar="BATCH_SIZE", min=1, help="training rows per forward pass"),
]
GradientAccumulationSteps = Annotated[
    int,
    typer.Option(
        envvar="GRADIENT_ACCUMULATION_STEPS",
        min=1,
        help="forward passes per optimizer step",
    ),
]
GenerationTokenBudget = Annotated[
    int,
    typer.Option(
        envvar="GENERATION_TOKEN_BUDGET",
        min=1,
        help="tokens per model.generate call, prompts plus new tokens",
    ),
]
IfevalBatchSize = Annotated[
    int,
    typer.Option(
        envvar="IFEVAL_BATCH_SIZE", min=1, help="prompts per batch in lm-eval's IFEval"
    ),
]
GeneralDataset = Annotated[str, typer.Option(envvar="GENERAL_DATASET")]
CodeDataset = Annotated[str, typer.Option(envvar="CODE_DATASET")]
GeneralEvaluations = Annotated[
    list[str], typer.Option("--general-evaluation", envvar="GENERAL_EVALUATIONS")
]
CodeEvaluations = Annotated[
    list[str], typer.Option("--code-evaluation", envvar="CODE_EVALUATIONS")
]


def has_key(config: Config, key: str) -> bool:
    return key in config


def is_str(value: Any) -> bool:
    return isinstance(value, str)


def is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def is_int(value: Any) -> bool:
    # bool is a subclass of int, so `seed: true` would otherwise pass
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    return is_int(value) or isinstance(value, float)


def is_list(value: Any) -> bool:
    return isinstance(value, list)


def is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def is_regime(value: Any) -> bool:
    return value in set(Regime)


def is_recursive(config: Config) -> bool:
    return config.get("generations", 0) > 0


def is_valid_config_shape(config: Any) -> bool:
    return is_dict(config) and all(
        (
            has_key(config, "model_id") and is_str(config["model_id"]),
            has_key(config, "quantize") and is_bool(config["quantize"]),
            has_key(config, "dataset") and is_str(config["dataset"]),
            has_key(config, "test_fraction") and is_number(config["test_fraction"]),
            has_key(config, "split_seed") and is_int(config["split_seed"]),
            has_key(config, "train_size") and is_int(config["train_size"]),
            has_key(config, "batch_size") and is_int(config["batch_size"]),
            has_key(config, "gradient_accumulation_steps")
            and is_int(config["gradient_accumulation_steps"]),
            has_key(config, "generation_token_budget")
            and is_int(config["generation_token_budget"]),
            has_key(config, "ifeval_batch_size")
            and is_int(config["ifeval_batch_size"]),
            has_key(config, "seed") and is_int(config["seed"]),
            has_key(config, "data_seed") and is_int(config["data_seed"]),
            has_key(config, "subsample_seed") and is_int(config["subsample_seed"]),
            has_key(config, "synthetic_fraction")
            and is_number(config["synthetic_fraction"]),
            has_key(config, "generations") and is_int(config["generations"]),
            has_key(config, "evaluations") and is_list(config["evaluations"]),
            not is_recursive(config)
            or (has_key(config, "regime") and is_regime(config["regime"])),
            not has_key(config, "gen_0_run") or is_str(config["gen_0_run"]),
        )
    )


def get_config_name(task: Task, percent: int, seed: int) -> str:
    return f"{task}-f{percent}-g0-s{seed}.yaml"


# "recursion" sorts after "f", so a run in name order trains each gen_0_run before the recursions on it
def get_recursion_config_name(
    task: Task, regime: Regime, generations: int, seed: int
) -> str:
    return f"{task}-recursion-{regime}-g{generations}-s{seed}.yaml"


def get_shared_settings(
    model_id: str,
    quantize: bool,
    test_fraction: float,
    split_seed: int,
    train_size: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    generation_token_budget: int,
    ifeval_batch_size: int,
) -> Config:
    """The settings every run of the experiment has in common."""
    return {
        "model_id": model_id,
        "quantize": quantize,
        "test_fraction": test_fraction,
        "split_seed": split_seed,
        "train_size": train_size,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "generation_token_budget": generation_token_budget,
        "ifeval_batch_size": ifeval_batch_size,
    }


def get_config_dict(
    percent: int,
    seed: int,
    dataset: str,
    evaluations: list[str],
    shared: Config,
) -> Config:
    return {
        **shared,
        "dataset": dataset,
        "seed": seed,
        "data_seed": seed,
        # the mixture-subsample seed is derived as 1000 + seed (../docs/experimental-design.md:41)
        "subsample_seed": 1000 + seed,
        "synthetic_fraction": percent / 100,
        "generations": 0,
        "evaluations": evaluations,
    }


def get_recursion_config_dict(
    task: Task,
    regime: Regime,
    generations: int,
    seed: int,
    dataset: str,
    evaluations: list[str],
    shared: Config,
) -> Config:
    """A run whose generation 0 is the f0 run of the same task and seed."""
    return {
        **get_config_dict(0, seed, dataset, evaluations, shared),
        "generations": generations,
        "regime": str(regime),
        "gen_0_run": Path(get_config_name(task, 0, seed)).stem,
    }


def task_settings(
    general_dataset: str,
    code_dataset: str,
    general_evaluations: list[str],
    code_evaluations: list[str],
) -> dict[Task, tuple[str, list[str]]]:
    """Each task's (dataset, evaluations)."""
    return {
        Task.GENERAL: (general_dataset, general_evaluations),
        Task.CODE: (code_dataset, code_evaluations),
    }


def dose_runs(
    tasks: list[Task], seeds: list[int], percentages: list[int]
) -> Iterator[tuple[Task, int, int]]:
    """Every one-generation run as (task, percent, seed)."""
    for task in tasks:
        for percent in percentages:
            for seed in seeds:
                yield task, percent, seed


def recursion_runs(
    tasks: list[Task], seeds: list[int], regimes: list[Regime]
) -> Iterator[tuple[Task, Regime, int]]:
    """Every recursion run as (task, regime, seed)."""
    for task in tasks:
        for regime in regimes:
            for seed in seeds:
                yield task, regime, seed


def dir_entries(directory: Path) -> list[Path]:
    """Everything directly inside directory, files and subfolders alike; [] when it doesn't exist."""
    if not directory.exists():
        return []
    return list(directory.iterdir())
