from typing import ClassVar, Protocol, TypedDict


class Message(TypedDict):
    id: str
    role: str  # "user" | "assistant"
    content: str  # the key the chat template reads


# the Llama 3 chat template injects today's date unless pinned
CHAT_TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}


class Thread(TypedDict):
    id: str
    messages: list[Message]
    chat_template_kwargs: dict[
        str, str
    ]  # TRL passes it to the chat template per row; SFTConfig has no setting for it


class DatasetAdapter(Protocol):
    name: ClassVar[str]

    def load(self) -> list[Thread]: ...
