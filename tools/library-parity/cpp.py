"""Reads the classes and functions that QuantLib's headers declare."""

import bisect
import re
from dataclasses import dataclass, field
from pathlib import Path

SKIPPED_FILES = {"all.hpp", "quantlib.hpp"}
NOT_NAMES = {
    "if", "for", "while", "switch", "return", "sizeof", "operator", "throw",
    "catch", "defined", "decltype", "static_assert", "noexcept", "alignas",
}


@dataclass
class CppClass:
    name: str
    methods: set[str] = field(default_factory=set)
    constructors: int = 0


@dataclass
class Header:
    path: str
    lines: int
    classes: list[CppClass]
    functions: set[str]
    # enums and aliases
    types: set[str]


def _strip(text: str) -> str:
    """Removes comments, literals and preprocessor lines, keeping offsets."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group())
    text = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"', blank, text, flags=re.S)
    text = re.sub(r"\[\[.*?\]\]", blank, text, flags=re.S)
    return re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", blank, text, flags=re.M)


CLASS = re.compile(
    r"\b(class|struct)\s+(?:\[\[\w+\]\]\s+)?([A-Za-z_]\w*)(?:\s*<[^;{()]*>)?(?:\s+final)?"
    r"\s*(?::(?!:)[^;{]*)?\{"
)
NAMESPACE = re.compile(r"\b(?:namespace\s*[\w:]*|extern\s+\S*)\s*\{")
CALL = re.compile(r"([~A-Za-z_]\w*)\s*\(")
ACCESS = re.compile(r"\b(public|protected|private)\s*:(?!:)")


def _matching(text: str, start: int, opening: str, closing: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def _declarations(text: str):
    """The text at the top level of a scope, without nested braces, split
    into statements, each with its offset."""
    start = i = 0
    while i < len(text):
        c = text[i]
        if c == "(":
            i = _matching(text, i, "(", ")")
        elif c == "{":
            yield start, text[start:i]
            i = _matching(text, i, "{", "}")
            start = i + 1
        elif c == ";":
            yield start, text[start:i]
            start = i + 1
        i += 1


def _without_nested(body: str) -> str:
    """`body` with the contents of its braces blanked."""
    result = []
    i = 0
    while (brace := body.find("{", i)) >= 0:
        end = _matching(body, brace, "{", "}")
        result.append(body[i : brace + 1] + " " * (end - brace - 1))
        i = end
    return "".join(result) + body[i:]


def _function_name(statement: str) -> str | None:
    if re.search(r"\b(?:using|typedef|friend)\b", statement):
        return None
    # `std::function<Real(Real)>` is not a function called `Real`
    previous = ""
    while previous != statement:
        previous = statement
        statement = re.sub(r"<[^<>]*>", " ", statement)
    if "(" not in statement or "=" in statement.split("(")[0]:
        return None
    match = CALL.search(statement)
    if match is None or match.group(1) in NOT_NAMES or "operator" in statement.split("(")[0]:
        return None
    # `Class::method(` defines what is declared elsewhere
    if statement[: match.start()].rstrip().endswith("::"):
        return None
    return match.group(1)


def _parse_class(name: str, kind: str, body: str) -> CppClass:
    result = CppClass(name)
    switches = [(0, kind == "struct")] + [
        (m.end(), m.group(1) == "public") for m in ACCESS.finditer(_without_nested(body))
    ]
    offsets = [offset for offset, _ in switches]
    for offset, statement in _declarations(body):
        function = _function_name(statement)
        if function is None:
            continue
        at = offset + statement.index(function)
        if not switches[bisect.bisect_right(offsets, at) - 1][1]:
            continue
        if function == name:
            if "= delete" not in statement:
                result.constructors += 1
        elif not function.startswith("~"):
            result.methods.add(function)
    return result


def _parse_scope(text: str, classes: list[CppClass], functions: set[str]) -> None:
    """Collects what is declared at namespace level."""
    i = 0
    plain = []
    while i < len(text):
        brace = text.find("{", i)
        if brace < 0:
            plain.append(text[i:])
            break
        head_start = max(text.rfind(";", 0, brace), text.rfind("}", 0, brace), i - 1) + 1
        head = text[head_start : brace + 1]
        end = _matching(text, brace, "{", "}")
        inner = text[brace + 1 : end]
        class_match = CLASS.search(head)
        if NAMESPACE.search(head):
            plain.append(text[i:head_start])
            # what is in `detail` is not for users
            if not re.search(r"namespace\s+(?:\w*detail\w*|\{)", head, re.I):
                _parse_scope(inner, classes, functions)
        elif class_match and "enum" not in head.split(class_match.group(1))[0]:
            plain.append(text[i:head_start])
            classes.append(_parse_class(class_match.group(2), class_match.group(1), inner))
        else:
            plain.append(text[i : end + 1])
        i = end + 1
    for _, statement in _declarations("".join(plain)):
        function = _function_name(statement)
        if function is not None:
            functions.add(function)


def headers(root: Path) -> list[Header]:
    """Every header of `root` (QuantLib's `ql`) except `legacy/`."""
    result = []
    for path in sorted(root.rglob("*.hpp")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("legacy/") or path.name in SKIPPED_FILES:
            continue
        text = path.read_text(encoding="latin-1")
        lines = text.count("\n")
        source = path.with_suffix(".cpp")
        if source.exists():
            lines += source.read_text(encoding="latin-1").count("\n")
        classes: list[CppClass] = []
        functions: set[str] = set()
        _parse_scope(_strip(text), classes, functions)
        types = {
            m.group(1) or m.group(2)
            for m in re.finditer(
                r"^ {0,4}(?:enum\s+(?:class\s+|struct\s+)?(\w+)|using\s+(\w+)\s*=)", _strip(text), re.M
            )
        } | set(re.findall(r"^ {0,4}typedef\s[^;]*?(\w+)\s*;", _strip(text), re.M))
        result.append(Header(relative, lines, classes, functions, types))
    return result
