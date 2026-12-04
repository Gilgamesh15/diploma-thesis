import logging
from typing import Annotated

import typer
import yaml

from utils import (
    BIN_DIR,
    CONFIGS_DIR,
    CodeDataset,
    CodeEvaluations,
    GeneralDataset,
    GeneralEvaluations,
    ModelId,
    Quantize,
    SplitSeed,
    Task,
    TestFraction,
    get_config_dict,
    get_config_name,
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
    generations: Annotated[int, typer.Option(envvar="GENERATIONS")],
    seed: Annotated[int, typer.Option(envvar="SEED")],
    model_id: ModelId,
    quantize: Quantize,
    test_fraction: TestFraction,
    split_seed: SplitSeed,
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

    directory = BIN_DIR if bin else CONFIGS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / get_config_name(task, percent, generations, seed)
    # with no input to answer, confirm aborts, so the file is kept
    if path.exists():
        typer.confirm(f"{path} exists. Overwrite it?", abort=True)

    dataset, evaluations = task_settings(
        general_dataset, code_dataset, general_evaluations, code_evaluations
    )[task]
    config = get_config_dict(
        percent,
        generations,
        seed,
        dataset,
        evaluations,
        model_id,
        quantize,
        test_fraction,
        split_seed,
    )
    path.write_text(yaml.safe_dump(config))
    log.info("wrote %s", path)


if __name__ == "__main__":
    typer.run(main)
