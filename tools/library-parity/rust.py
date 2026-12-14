"""Finds names in the port's sources."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DEFINITION = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:struct|enum|trait|type|fn|const|static|mod)\s+(\w+)", re.M
)
TYPE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type)\s+(\w+)", re.M)
FUNCTION = re.compile(r"\bfn\s+(\w+)")


def key(name: str) -> str:
    """Names differ only in case and underscores between the languages."""
    return name.replace("_", "").lower()


@dataclass
class Port:
    # key of a name -> files defining it
    definitions: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # the same for types only
    types: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # any identifier, also in comments -> files
    words: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # file -> keys of its functions
    functions: dict[str, set[str]] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)


def read(crates: Path) -> Port:
    port = Port()
    for path in sorted(crates.glob("*/src/**/*.rs")):
        # what only the unit tests define is not part of the library
        text = re.split(r"^#\[cfg\(test\)\]\s*\nmod ", path.read_text(), flags=re.M)[0]
        file = path.relative_to(crates).as_posix()
        port.texts[file] = text
        for name in dict.fromkeys(map(key, DEFINITION.findall(text))):
            port.definitions[name].append(file)
        for name in dict.fromkeys(map(key, TYPE.findall(text))):
            port.types[name].append(file)
        for word in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", text)):
            port.words[word].append(file)
        port.functions[file] = set(map(key, FUNCTION.findall(text)))
    return port
