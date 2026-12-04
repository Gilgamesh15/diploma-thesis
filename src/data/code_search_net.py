import ast
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, TypeGuard

from datasets import load_dataset

from src.data.base import CHAT_TEMPLATE_KWARGS, Thread
from src.utils import none_on, only

Function = ast.FunctionDef | ast.AsyncFunctionDef
Row = dict[str, Any]


class Candidate(NamedTuple):
    """A dataset row plus its parsed function, so the code is parsed once."""

    row: Row
    fn: Function


@dataclass(frozen=True)
class CodeSearchNet:
    name: ClassVar[str] = "code_search_net"

    loc_min: int = 4
    loc_max: int = 60
    docstring_min_words: int = 8
    docstring_max_words: int = 150

    def load(self) -> list[Thread]:
        raw = (
            load_dataset("code-search-net/code_search_net", "python", split="train")
            .select_columns(["repository_name", "func_code_string", "func_code_url"])
            .to_list()
        )
        # 4,011 train rows are Python 2-era code that Python 3 rejects
        parse = none_on(SyntaxError)(ast.parse)
        # a generator, so the parse trees of rejected rows are freed instead of all 412k being held at once
        candidates = (
            Candidate(r, _root_function(tree))
            for r in raw
            if (tree := parse(r["func_code_string"])) is not None
        )
        return [
            _row_to_thread(c)
            for c in candidates
            if _is_kept(
                c.fn,
                self.loc_min,
                self.loc_max,
                self.docstring_min_words,
                self.docstring_max_words,
            )
        ]


def _is_kept(
    fn: Function,
    loc_min: int,
    loc_max: int,
    docstring_min_words: int,
    docstring_max_words: int,
) -> bool:
    return (
        _is_not_private(fn)
        and _is_not_test(fn)
        and _is_not_method(fn)
        and _returns_value(fn)
        and _has_docstring(fn)
        and docstring_min_words <= _docstring_words(fn) <= docstring_max_words
        and loc_min <= _body_loc(fn) <= loc_max
    )


def _root_function(module: ast.Module) -> Function:
    node = only(module.body)
    if node is None or not _is_function(node):
        raise ValueError(
            f"expected one function at the root, got {ast.dump(module)[:80]}"
        )
    return node


def _is_function(node: ast.stmt) -> TypeGuard[Function]:
    return isinstance(node, Function)


def _is_not_private(fn: Function) -> bool:
    return not fn.name.startswith("_")


def _is_not_test(fn: Function) -> bool:
    return not fn.name.startswith("test_")


def _is_not_method(fn: Function) -> bool:
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    return not (args and args[0] in ("self", "cls"))


def _returns_value(fn: Function) -> bool:
    return any(
        isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)) for n in ast.walk(fn)
    )


def _has_docstring(fn: Function) -> bool:
    return bool(ast.get_docstring(fn))


def _doc_paragraph(fn: Function) -> str:
    return " ".join((ast.get_docstring(fn, clean=True) or "").split("\n\n")[0].split())


def _docstring_words(fn: Function) -> int:
    return len(_doc_paragraph(fn).split())


def _line_span(node: ast.stmt) -> int:
    return node.end_lineno - node.lineno + 1


def _body_loc(fn: Function) -> int:
    return _line_span(fn) - _line_span(fn.body[0])


def _signature(fn: Function) -> str:
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"{prefix} {fn.name}({ast.unparse(fn.args)}){returns}:"


def _prompt(name: str, doc: str, signature: str) -> str:
    return (
        f"Write a Python function `{name}` that does the following.\n\n{doc}\n\n"
        f"Signature:\n```python\n{signature}\n```\n\nReturn only the complete function in a single Python code block."
    )


def _response(code: str) -> str:
    return f"```python\n{code}\n```"


def _row_to_thread(c: Candidate) -> Thread:
    url = c.row["func_code_url"]
    prompt = _prompt(c.fn.name, _doc_paragraph(c.fn), _signature(c.fn))
    response = _response(c.row["func_code_string"].strip("\n"))
    return {
        "id": url,
        "messages": [
            {"id": f"{url}#prompt", "role": "user", "content": prompt},
            {"id": f"{url}#response", "role": "assistant", "content": response},
        ],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }
