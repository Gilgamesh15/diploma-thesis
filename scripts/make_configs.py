import logging
import shutil
from pathlib import Path
from typing import Annotated

import typer
import yaml

from utils import (
    BIN_DIR,
    CodeDataset,
    CodeEvaluations,
    GeneralDataset,
    GeneralEvaluations,
    ModelId,
    Quantize,
    SplitSeed,
    Task,
    TestFraction,
    dir_entries,
    get_config_dict,
    get_config_name,
    runs,
    task_settings,
)

log = logging.getLogger(__name__)


def report_cleared(contents: list[Path], bin_dir: Path) -> None:
    log.info("cleared %d files from %s", len(contents), bin_dir)


def main(
    model_id: ModelId,
    quantize: Quantize,
    test_fraction: TestFraction,
    split_seed: SplitSeed,
    general_dataset: GeneralDataset,
    code_dataset: CodeDataset,
    general_evaluations: GeneralEvaluations,
    code_evaluations: CodeEvaluations,
    task: Annotated[list[Task], typer.Option(envvar="TASKS")],
    seed: Annotated[list[int], typer.Option(envvar="SEEDS")],
    percent: Annotated[
        list[int],
        typer.Option(
            envvar="PERCENTAGES", min=0, max=100, help="synthetic shares, 0 to 100"
        ),
    ],
    generations: Annotated[
        int,
        typer.Option(envvar="GENERATIONS", help="generations of the recursive runs"),
    ],
) -> None:
    """Clear configs/.bin, then write a config for every run into it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    contents = dir_entries(BIN_DIR)
    if contents:
        shutil.rmtree(BIN_DIR)
        report_cleared(contents, BIN_DIR)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    settings = task_settings(
        general_dataset, code_dataset, general_evaluations, code_evaluations
    )
    all_runs = list(runs(task, seed, percent, generations))
    for run in all_runs:
        run_task, run_percent, run_generations, run_seed = run
        dataset, evaluations = settings[run_task]
        run_config = get_config_dict(
            run_percent,
            run_generations,
            run_seed,
            dataset,
            evaluations,
            model_id,
            quantize,
            test_fraction,
            split_seed,
        )
        run_path = BIN_DIR / get_config_name(
            run_task, run_percent, run_generations, run_seed
        )
        run_path.write_text(yaml.safe_dump(run_config))
    log.info("done: wrote %d configs into %s", len(all_runs), BIN_DIR)


if __name__ == "__main__":
    typer.run(main)
