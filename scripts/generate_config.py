import logging
from typing import Annotated

import typer
import yaml

from utils import (
    BIN_DIR,
    CONFIGS_DIR,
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
    get_config_dict,
    get_config_name,
    get_filtered_config_dict,
    get_filtered_config_name,
    get_gen_0_run,
    get_recursion_config_dict,
    get_recursion_config_name,
    get_sampled_config_name,
    get_shared_settings,
    parse_filter,
    task_settings,
)

log = logging.getLogger(__name__)


def main(
    task: Annotated[Task, typer.Option(envvar="TASK")],
    percent: Annotated[
        int,
        typer.Option(
            envvar="PERCENT", min=0, max=100, help="synthetic share, 0 to 100"
        ),
    ],
    generations: Annotated[
        int,
        typer.Option(
            envvar="GENERATIONS",
            min=0,
            help="0 for a one-generation run; above 0, a recursion run on the f0 run",
        ),
    ],
    seed: Annotated[int, typer.Option(envvar="SEED")],
    regime: Annotated[
        Regime, typer.Option(envvar="REGIME", help="used only when generations > 0")
    ],
    filter: Annotated[
        list[str],
        typer.Option(
            "--filter",
            default_factory=list,
            help='a dataset filter from src/filters/registry.py as "name:key=value,key=value", e.g. perplexity:keep=lowest; repeat for several',
        ),
    ],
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
    bin: Annotated[
        bool,
        typer.Option(
            "--bin/--no-bin",
            help=f"write into {BIN_DIR}, which make_configs.py clears; "
            f"--no-bin writes into {CONFIGS_DIR}, where it is kept",
        ),
    ] = True,
) -> None:
    """Write the config for one run; an existing file is overwritten only if you agree."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # a recursion run's generation 0 is the f0 run, so it has no synthetic share of its own
    if generations > 0 and percent != 0:
        raise typer.BadParameter(
            "must be 0 when generations > 0", param_hint="--percent"
        )

    directory = BIN_DIR if bin else CONFIGS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    name = (
        get_recursion_config_name(task, regime, generations, seed)
        if generations > 0
        else get_config_name(task, percent, seed)
    )
    name = get_sampled_config_name(name, temperature, top_p, candidates_per_prompt)
    filters = [parse_filter(spec) for spec in filter]
    if filters:
        name = get_filtered_config_name(name, filters)
    path = directory / name
    # with no input to answer, confirm aborts, so the file is kept
    if path.exists():
        typer.confirm(f"{path} exists. Overwrite it?", abort=True)

    dataset, evaluations = task_settings(
        general_dataset, code_dataset, general_evaluations, code_evaluations
    )[task]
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
    config = (
        get_recursion_config_dict(
            task,
            regime,
            generations,
            seed,
            dataset,
            evaluations,
            shared,
            get_gen_0_run(task, seed),
        )
        if generations > 0
        else get_config_dict(percent, seed, dataset, evaluations, shared)
    )
    if filters:
        config = get_filtered_config_dict(config, filters)
    path.write_text(yaml.safe_dump(config))
    log.info("wrote %s", path)


if __name__ == "__main__":
    typer.run(main)
