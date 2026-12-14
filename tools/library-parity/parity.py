#!/usr/bin/env python3
"""Writes LIBRARY_PARITY.md: where each QuantLib header is in the port.

    tools/library-parity/parity.py            # rewrite the file
    tools/library-parity/parity.py --check    # fail if it is out of date
    tools/library-parity/parity.py --methods  # list methods not found (stdout)

A class is found if the port defines a type of the same name, or else names it
in the documentation of what replaces it. What is found neither way must be in
notes.toml, or the script fails and says what is missing.
"""

import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import cpp
import rust

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REFERENCE = ROOT / "reference" / "QuantLib" / "ql"
OUTPUT = ROOT / "LIBRARY_PARITY.md"


class Notes:
    """What is known by hand about a header's classes."""

    def __init__(self, path: Path):
        data = tomllib.loads(path.read_text())
        self.homonyms = set(data.get("homonyms", []))
        # header -> name (or "*") -> (kind, reason)
        self.entries: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
        for stage, headers in data["stage"].items():
            for header, names in headers.items():
                self._add(header, names, "stage", stage)
        for header, entry in data["form"].items():
            self._add(header, entry["names"], "form", entry["why"])
        for header, why in data["cpp"].items():
            self._add(header, "*", "cpp", why)
        self.lacking: dict[str, dict] = data["lacking"]
        self.used: set[tuple[str, str]] = set()

    def _add(self, header: str, names, kind: str, why: str) -> None:
        for name in [names] if isinstance(names, str) else names:
            if name in self.entries[header]:
                raise SystemExit(f"notes.toml: {header}: {name} is there twice")
            self.entries[header][name] = (kind, why)

    def get(self, header: str, name: str):
        for candidate in (name, "*"):
            if candidate in self.entries.get(header, {}):
                self.used.add((header, candidate))
                return self.entries[header][candidate]
        return None

    def unused(self):
        return [
            f"notes.toml: {header} has no {name}"
            for header, names in self.entries.items()
            for name in names
            if (header, name) not in self.used
        ]


def words(path: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", path.lower())) - {"rustingale", "src", "rs", "hpp", "mod"}


def locate(port: rust.Port, header: str, name: str) -> str | None:
    """The file that defines `name`, or else the one that documents it."""
    stem = header.rsplit("/", 1)[-1][:-4]

    def score(file: str):
        text = port.texts[file]
        return (
            f"QuantLib::{name}`" in text,
            rust.key(stem) in rust.key(file),
            stem in text.lower(),
            len(words(header) & words(file)),
            not file.endswith(("/lib.rs", "/mod.rs")),
        )

    candidates = port.definitions.get(rust.key(name)) or port.words.get(name)
    return max(candidates, key=score) if candidates else None


def short(file: str) -> str:
    return file.removeprefix("rustingale-").replace("/src/", "/")


def describe(header: cpp.Header, port: rust.Port, notes: Notes, problems: list[str]):
    """The status of a header and its line in the table."""
    text = (REFERENCE / header.path).read_text(encoding="latin-1")
    if "will disappear in a future release" in text:
        return "empty", "deprecated: empty, or includes another header"

    names = [c.name for c in header.classes] + sorted(header.functions)
    names = list(dict.fromkeys(names or sorted(header.types) or ["*"]))
    files: Counter[str] = Counter()
    missing: dict[str, list[str]] = defaultdict(list)
    reasons: dict[str, list[str]] = defaultdict(list)
    kinds = Counter()
    for name in names:
        note = notes.get(header.path, name)
        file = locate(port, header.path, name)
        if note is None:
            if file is None:
                problems.append(f"{header.path}: {name} is not in the port nor in notes.toml")
                continue
            files[short(file)] += 1
            kinds["found"] += 1
            continue
        kind, why = note
        kinds[kind] += 1
        if kind == "stage":
            if rust.key(name) in port.types and name not in notes.homonyms:
                problems.append(f"{header.path}: {name} is in the port, but notes.toml says stage {why}")
            missing[why].append(name)
        else:
            reasons[why].append(name)

    lacking = notes.lacking.get(header.path)
    parts = [f"`{file}`" for file, _ in files.most_common(3)]
    if len(files) > 3:
        parts.append(f"{len(files) - 3} more")
    cell = ", ".join(parts)
    for why, what in reasons.items():
        text = why if len(what) == len(names) else f"{', '.join(f'`{n}`' for n in what)}: {why}"
        cell += ("; " if cell else "") + text
    for stage, what in missing.items():
        text = f"**stage {stage}**: {', '.join(f'`{n}`' for n in what)}"
        cell += ("; " if cell else "") + text

    if lacking:
        if not kinds["found"]:
            problems.append(f"notes.toml: {header.path} lacks something, but is not ported")
        cell += f"; **stage {lacking['stage']}**: {lacking['what']}"

    if kinds["stage"] or lacking:
        status = "part" if kinds["found"] else "missing"
    elif kinds["found"] or kinds["form"]:
        status = "ported"
    else:
        status = "cpp"
    return status, cell


LABELS = {
    "ported": "ported",
    "part": "in part",
    "missing": "**no**",
    "cpp": "not needed",
    "empty": "–",
}


def render(headers, port, notes) -> tuple[str, list[str]]:
    problems: list[str] = []
    counts: Counter[str] = Counter()
    lines: Counter[str] = Counter()
    stages: dict[str, Counter[str]] = defaultdict(Counter)
    tables: dict[str, list[str]] = defaultdict(list)
    for header in headers:
        status, cell = describe(header, port, notes, problems)
        counts[status] += 1
        lines[status] += header.lines
        for stage in set(re.findall(r"\*\*stage (\d+)\*\*", cell)):
            stages[stage][status] += 1
            stages[stage]["lines"] += header.lines if status == "missing" else 0
        directory, _, name = header.path.rpartition("/")
        tables[directory].append(f"| `{name}` | {LABELS[status]} | {cell} |")
    problems += notes.unused()
    paths = {header.path for header in headers}
    problems += [f"notes.toml: there is no {path}" for path in notes.lacking if path not in paths]

    out = [
        "# Where each QuantLib header is",
        "",
        "Written by `tools/library-parity/parity.py`; don't edit it. The notes on what",
        "is missing or has another form are in `tools/library-parity/notes.toml`, and the",
        "stages are those of `PORT_COMPLETION_PLAN.md`.",
        "",
        "Every header of QuantLib 1.44's `ql/`, except `ql/legacy/`, has a line. A class",
        "counts as ported when the port defines it or documents what replaces it. That",
        "says little about its methods, which were compared by name once, when this file",
        "was started, and nothing about its tests, which are in `TEST_PARITY.md`.",
        "",
        "| | Headers | C++ lines |",
        "|---|---:|---:|",
    ]
    for status, label in [
        ("ported", "Ported"),
        ("part", "Ported in part"),
        ("missing", "Not ported"),
        ("cpp", "Not needed in Rust"),
        ("empty", "Deprecated and empty"),
    ]:
        out.append(f"| {label} | {counts[status]} | {lines[status]:,} |")
    out.append(f"| Total | {sum(counts.values())} | {sum(lines.values()):,} |")
    out += [
        "",
        "| Stage | Headers to port | to complete | C++ lines of the former |",
        "|---|---:|---:|---:|",
    ]
    for stage in sorted(stages, key=int):
        c = stages[stage]
        out.append(f"| {stage} | {c['missing']} | {c['part']} | {c['lines']:,} |")
    for directory in sorted(tables):
        out += [
            "",
            f"## `ql/{directory}`" if directory else "## `ql`",
            "",
            "| Header | Ported | Where |",
            "|---|---|---|",
            *tables[directory],
        ]
    return "\n".join(out) + "\n", problems


def methods(headers, port) -> None:
    """Lists, for each class the port defines, its C++ methods whose name is
    not that of a function in the files defining it."""
    everywhere = set().union(*port.functions.values())
    for header in headers:
        for c in header.classes:
            files = port.types.get(rust.key(c.name))
            if not files:
                continue
            here = set().union(*(port.functions[f] for f in files))
            absent = sorted(
                (("" if rust.key(m) in everywhere else "!") + m)
                for m in c.methods
                if rust.key(m) not in here
            )
            if absent:
                print(f"{header.path} {c.name} [{short(files[0])}]: {' '.join(absent)}")


def main() -> int:
    if not REFERENCE.is_dir():
        print(f"{REFERENCE} is missing: unpack QuantLib 1.44 there", file=sys.stderr)
        return 2
    headers = cpp.headers(REFERENCE)
    port = rust.read(ROOT / "crates")
    if "--methods" in sys.argv:
        methods(headers, port)
        return 0
    text, problems = render(headers, port, Notes(HERE / "notes.toml"))
    for problem in problems:
        print(problem, file=sys.stderr)
    if "--check" in sys.argv:
        if OUTPUT.read_text() != text:
            print(f"{OUTPUT.name} is out of date: run {Path(__file__).name}", file=sys.stderr)
            return 1
    else:
        OUTPUT.write_text(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
