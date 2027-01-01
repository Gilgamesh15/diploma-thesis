import logging
import shutil
from pathlib import Path
from typing import Annotated

import typer
import yaml

from utils import (
    BIN_DIR,
    BatchSize,
    CandidatesPerPrompt,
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
    Temperature,
    TestFraction,
    TopP,
    TrainSize,
    dir_entries,
    dose_runs,
    get_base_config_name,
    get_config_dict,
    get_config_name,
    get_filter_entry,
    get_filtered_config_dict,
    get_filtered_config_name,
    get_gen_0_run,
    get_recursion_config_dict,
    get_recursion_config_name,
    get_run_settings,
    get_sampled_config_name,
    get_shared_settings,
    has_one_run_kind,
    parse_filter,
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
    temperature: Temperature,
    top_p: TopP,
    candidates_per_prompt: CandidatesPerPrompt,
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
    filter_spec: Annotated[
        list[str],
        typer.Option(
            "--filter",
            envvar="FILTERS",
            default_factory=list,
            help='a filtered run as "name:key=value,...": the run keys (task, percent or regime, '
            "candidates_per_prompt, temperature, top_p) pick the run, the rest are the filter's",
        ),
    ],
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
        temperature,
        top_p,
        candidates_per_prompt,
    )
    written = 0
    for run_task in task:
        for run_seed in seed:
            dataset, evaluations = settings[run_task]
            run_config = get_config_dict(0, run_seed, dataset, evaluations, shared)
            run_path = BIN_DIR / get_base_config_name(run_task, run_seed)
            run_path.write_text(yaml.safe_dump(run_config))
            written += 1
    for run_task, run_percent, run_seed in dose_runs(task, seed, percent):
        dataset, evaluations = settings[run_task]
        run_config = get_config_dict(
            run_percent, run_seed, dataset, evaluations, shared
        )
        run_path = BIN_DIR / get_sampled_config_name(
            get_config_name(run_task, run_percent, run_seed),
            temperature,
            top_p,
            candidates_per_prompt,
        )
        run_path.write_text(yaml.safe_dump(run_config))
        written += 1
    for run_task, run_regime, run_seed in recursion_runs(task, seed, regime):
        dataset, evaluations = settings[run_task]
        run_config = get_recursion_config_dict(
            run_task,
            run_regime,
            generations,
            run_seed,
            dataset,
            evaluations,
            shared,
            get_gen_0_run(run_task, run_seed),
        )
        run_path = BIN_DIR / get_sampled_config_name(
            get_recursion_config_name(run_task, run_regime, generations, run_seed),
            temperature,
            top_p,
            candidates_per_prompt,
        )
        run_path.write_text(yaml.safe_dump(run_config))
        written += 1
    for spec in filter_spec:
        entry = parse_filter(spec)
        run = get_run_settings(entry)
        filters = [get_filter_entry(entry)]
        if not has_one_run_kind(run):
            raise typer.BadParameter(
                f"{spec}: needs exactly one of percent and regime", param_hint="FILTERS"
            )
        # a run key left out keeps the grid's value
        run_shared = {**shared, **{k: v for k, v in run.items() if k in shared}}
        run_tasks = [Task(run["task"])] if "task" in run else task
        for run_task in run_tasks:
            for run_seed in seed:
                dataset, evaluations = settings[run_task]
                if "regime" in run:
                    run_regime = Regime(run["regime"])
                    run_config = get_recursion_config_dict(
                        run_task,
                        run_regime,
                        generations,
                        run_seed,
                        dataset,
                        evaluations,
                        run_shared,
                        get_gen_0_run(run_task, run_seed),
                    )
                    run_name = get_recursion_config_name(
                        run_task, run_regime, generations, run_seed
                    )
                else:
                    run_config = get_config_dict(
                        run["percent"], run_seed, dataset, evaluations, run_shared
                    )
                    run_name = get_config_name(run_task, run["percent"], run_seed)
                run_path = BIN_DIR / get_filtered_config_name(
                    get_sampled_config_name(
                        run_name,
                        run_shared["temperature"],
                        run_shared["top_p"],
                        run_shared["candidates_per_prompt"],
                    ),
                    filters,
                )
                run_path.write_text(
                    yaml.safe_dump(get_filtered_config_dict(run_config, filters))
                )
                written += 1
    log.info("done: wrote %d configs into %s", written, BIN_DIR)


if __name__ == "__main__":
    typer.run(main)
