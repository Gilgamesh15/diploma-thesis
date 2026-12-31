from dataclasses import dataclass
from typing import Any, ClassVar

from datasets import load_dataset

from src.data.base import CHAT_TEMPLATE_KWARGS, Thread

Row = dict[str, Any]


@dataclass(frozen=True)
class Dolly:
    name: ClassVar[str] = "dolly"

    def load(self) -> list[Thread]:
        raw = load_dataset("databricks/databricks-dolly-15k", split="train").to_list()
        # the dataset has no id column, so a row's index is its id
        return [_row_to_thread(str(i), r) for i, r in enumerate(raw)]


def _has_context(r: Row) -> bool:
    return bool(r["context"].strip())


def _prompt(r: Row) -> str:
    return (
        f"{r['instruction']}\n\n{r['context']}" if _has_context(r) else r["instruction"]
    )


def _row_to_thread(id: str, r: Row) -> Thread:
    return {
        "id": id,
        "messages": [
            {"id": f"{id}#prompt", "role": "user", "content": _prompt(r)},
            {"id": f"{id}#response", "role": "assistant", "content": r["response"]},
        ],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }
