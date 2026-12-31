from typing import ClassVar, Protocol, TypedDict


class Message(TypedDict):
    id: str
    role: str  # "user" | "assistant"
    content: str  # the key the chat template reads


# the Llama 3 chat template injects today's date unless pinned
CHAT_TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}

PAD_TOKEN = "<|finetune_right_pad_id|>"


class Thread(TypedDict):
    id: str
    messages: list[Message]
    chat_template_kwargs: dict[
        str, str
    ]  # TRL passes it to the chat template per row; SFTConfig has no setting for it


def to_prompt_completion(thread: Thread) -> dict:
    """The thread as a TRL prompt/completion row: only its final answer is trained on."""
    *prompt, final = thread["messages"]
    return {
        "prompt": prompt,
        "completion": [final],
        "chat_template_kwargs": thread["chat_template_kwargs"],
    }


class DatasetAdapter(Protocol):
    name: ClassVar[str]

    def load(self) -> list[Thread]: ...
