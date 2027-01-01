import logging
import shutil
from pathlib import Path
from typing import Annotated

import typer
import yaml

from utils import (
    BIN_DIR,
    BatchSize,
    CodeDataset,
    CodeEvaluations,
    GeneralDataset,
    GeneralEvaluations,
    GenerationTokenBudget,
    GradientAccumulationSteps,
    IfevalBatchSize,
    ModelId,
    Quantize,
    Regime,
    SplitSeed,
    Task,
    TestFraction,
    TrainSize,
    dir_entries,
    dose_runs,
    get_config_dict,
    get_config_name,
    get_recursion_config_dict,
    get_recursion_config_name,
    get_shared_settings,
    recursion_runs,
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
    train_size: TrainSize,
    batch_size: BatchSize,
    gradient_accumulation_steps: GradientAccumulationSteps,
    generation_token_budget: GenerationTokenBudget,
    ifeval_batch_size: IfevalBatchSize,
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
        typer.Option(
            envvar="GENERATIONS", min=1, help="generations of the recursion runs"
        ),
    ],
    regime: Annotated[list[Regime], typer.Option(envvar="REGIMES")],
) -> None:
    """Clear configs/.bin, then write a config for every run into it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # every recursion run starts from its seed's f0 run
    if 0 not in percent:
        raise typer.BadParameter("must include 0", param_hint="PERCENTAGES")

    contents = dir_entries(BIN_DIR)
    if contents:
        shutil.rmtree(BIN_DIR)
        report_cleared(contents, BIN_DIR)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    settings = task_settings(
        general_dataset, code_dataset, general_evaluations, code_evaluations
    )
    shared = get_shared_settings(
        model_id,
        quantize,
        test_fraction,
        split_seed,
        train_size,
        batch_size,
        gradient_accumulation_steps,
        generation_token_budget,
        ifeval_batch_size,
    )
    written = 0
    for run_task, run_percent, run_seed in dose_runs(task, seed, percent):
        dataset, evaluations = settings[run_task]
        run_config = get_config_dict(
            run_percent, run_seed, dataset, evaluations, shared
        )
        run_path = BIN_DIR / get_config_name(run_task, run_percent, run_seed)
        run_path.write_text(yaml.safe_dump(run_config))
        written += 1
    for run_task, run_regime, run_seed in recursion_runs(task, seed, regime):
        dataset, evaluations = settings[run_task]
        run_config = get_recursion_config_dict(
            run_task, run_regime, generations, run_seed, dataset, evaluations, shared
        )
        run_path = BIN_DIR / get_recursion_config_name(
            run_task, run_regime, generations, run_seed
        )
        run_path.write_text(yaml.safe_dump(run_config))
        written += 1
    log.info("done: wrote %d configs into %s", written, BIN_DIR)


if __name__ == "__main__":
    typer.run(main)
