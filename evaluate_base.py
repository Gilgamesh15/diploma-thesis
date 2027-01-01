import shutil
import sys
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

from src.config import load_yaml
from src.data.base import PAD_TOKEN
from src.data.registry import DATASETS
from src.data.utils import split
from src.eval.registry import EVALUATIONS
from src.train.train_lora import load_base
from src.utils import write_jsonl

RESULTS_DIR = Path("results")


def main(config_path: Path) -> None:
    """The untrained base model's evaluations, on the same test split the adapters are evaluated on."""
    cfg = load_yaml(config_path)
    run_dir = RESULTS_DIR / config_path.stem
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    rows = DATASETS[cfg["dataset"]]().load()
    test_rows, _ = split(rows, cfg["test_fraction"], cfg["split_seed"])
    test = Dataset.from_list(test_rows)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    tok.pad_token = PAD_TOKEN

    pending = [n for n in cfg["evaluations"] if not (raw_dir / f"{n}.jsonl").exists()]
    if not pending:
        return
    # quantized as in training, so the reference differs from the adapters only by the adapter
    model = load_base(cfg["model_id"], cfg["quantize"]).eval()
    for name in pending:
        write_jsonl(
            raw_dir / f"{name}.jsonl",
            EVALUATIONS[name].run(
                model,
                tok,
                test,
                cfg["generation_token_budget"],
                cfg["ifeval_batch_size"],
            ),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
