from dataclasses import dataclass
from typing import Any, ClassVar

from datasets import load_dataset

from src.data.base import CHAT_TEMPLATE_KWARGS, Message, Thread
from src.data.utils import group_by, walk
from src.utils import first, only, pipe, rstrip

Row = dict[str, Any]


@dataclass(frozen=True)
class Oasst1:
    """One conversation per tree: the rank-0 reply at each assistant turn, as in timdettmers/openassistant-guanaco."""

    name: ClassVar[str] = "oasst1"

    def load(self) -> list[Thread]:
        raw = load_dataset("OpenAssistant/oasst1", split="train+validation").to_list()
        kept = [m for m in raw if _is_kept(m)]
        children = group_by(
            [m for m in kept if not _is_root(m)], lambda m: m["parent_id"]
        )
        # user follow-ups are unranked; guanaco continues with the first one in dataset order
        step = pipe(lambda m: children.get(m["message_id"], []), first, only)
        roots = [m for m in kept if _is_root(m)]
        # an unanswered final prompt gets no loss, and perplexity scores the last message as the answer
        paths = [rstrip(list(walk(root, step)), _is_prompter) for root in roots]
        return [_row_to_thread(path) for path in paths if path]


def _is_kept(m: Row) -> bool:
    return (
        _is_english(m)
        and _is_not_deleted(m)
        and (_is_prompter(m) or (_is_reviewed(m) and _is_top_ranked(m)))
    )


def _is_root(m: Row) -> bool:
    return m["parent_id"] is None


def _is_prompter(m: Row) -> bool:
    return m["role"] == "prompter"


def _is_english(m: Row) -> bool:
    return m["lang"] == "en"


def _is_not_deleted(m: Row) -> bool:
    return not m["deleted"]


def _is_reviewed(m: Row) -> bool:
    return m["review_result"] is True


def _is_top_ranked(m: Row) -> bool:
    return m["rank"] == 0


def _row_to_thread(path: list[Row]) -> Thread:
    return {
        "id": path[0]["message_tree_id"],
        "messages": [_row_to_message(m) for m in path],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }


def _row_to_message(m: Row) -> Message:
    return {
        "id": m["message_id"],
        "role": "user" if m["role"] == "prompter" else "assistant",
        "content": m["text"],
    }
