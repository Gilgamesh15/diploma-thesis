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


def is_valid_config_shape(config: Any) -> bool:
    return is_dict(config) and all(
        (
            has_key(config, "model_id") and is_str(config["model_id"]),
            has_key(config, "quantize") and is_bool(config["quantize"]),
            has_key(config, "dataset") and is_str(config["dataset"]),
            has_key(config, "test_fraction") and is_number(config["test_fraction"]),
            has_key(config, "split_seed") and is_int(config["split_seed"]),
            has_key(config, "seed") and is_int(config["seed"]),
            has_key(config, "data_seed") and is_int(config["data_seed"]),
            has_key(config, "synthetic_fraction")
            and is_number(config["synthetic_fraction"]),
            has_key(config, "generations") and is_int(config["generations"]),
            has_key(config, "evaluations") and is_list(config["evaluations"]),
        )
    )


def get_config_name(task: Task, percent: int, generations: int, seed: int) -> str:
    return f"{task}-f{percent}-g{generations}-s{seed}.yaml"


def get_config_dict(
    percent: int,
    generations: int,
    seed: int,
    dataset: str,
    evaluations: list[str],
    model_id: str,
    quantize: bool,
    test_fraction: float,
    split_seed: int,
) -> Config:
    return {
        "model_id": model_id,
        "quantize": quantize,
        "dataset": dataset,
        "test_fraction": test_fraction,
        "split_seed": split_seed,
        "seed": seed,
        "data_seed": seed,
        "synthetic_fraction": percent / 100,
        "generations": generations,
        "evaluations": evaluations,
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


def runs(
    tasks: list[Task], seeds: list[int], percentages: list[int], generations: int
) -> Iterator[tuple[Task, int, int, int]]:
    """Every run as (task, percent, generations, seed)."""
    for task in tasks:
        for percent in percentages:
            for seed in seeds:
                yield task, percent, 0, seed

    # one run trains and evaluates every generation from 0 to generations
    for task in tasks:
        for seed in seeds:
            yield task, 0, generations, seed


def dir_entries(directory: Path) -> list[Path]:
    """Everything directly inside directory, files and subfolders alike; [] when it doesn't exist."""
    if not directory.exists():
        return []
    return list(directory.iterdir())
