"""Bug injectors: every small edit that could break a source file.

Edits are located with `ast` but applied to the text, so the rest of the file keeps
its formatting. Whether an edit really breaks anything is decided by the validator.
"""

import ast
from collections.abc import Iterator
from dataclasses import dataclass

SETTINGS = "settings.py"  # constants in this file are sabotaged as configuration

# operator -> [(replacement, kind)]
_COMPARE = {
    ast.Lt: ("<", [("<=", "off_by_one"), (">", "operator")]),
    ast.LtE: ("<=", [("<", "off_by_one"), (">=", "operator")]),
    ast.Gt: (">", [(">=", "off_by_one"), ("<", "operator")]),
    ast.GtE: (">=", [(">", "off_by_one"), ("<=", "operator")]),
    ast.Eq: ("==", [("!=", "operator")]),
    ast.NotEq: ("!=", [("==", "operator")]),
}
_BINARY = {
    ast.Add: ("+", ["-"]),
    ast.Sub: ("-", ["+"]),
    ast.Mult: ("*", ["+"]),
    ast.Div: ("/", ["//", "*"]),
    ast.FloorDiv: ("//", ["/"]),
    ast.Mod: ("%", ["//"]),
}
_BOOLEAN = {ast.And: ("and", "or"), ast.Or: ("or", "and")}


@dataclass(frozen=True)
class Bug:
    kind: str
    file: str
    line: int  # first line changed, 1-based
    end_line: int
    start: int  # character offsets into the correct file
    end: int
    before: str
    after: str


class _Source:
    def __init__(self, name: str, text: str):
        if not text.isascii():  # ast columns count bytes
            raise ValueError(f"{name}: source files must be ASCII")
        self.name = name
        self.text = text
        self.tree = ast.parse(text)
        self._offsets = [0]
        for line in text.splitlines(keepends=True):
            self._offsets.append(self._offsets[-1] + len(line))

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (
            self._offsets[node.lineno - 1] + node.col_offset,
            self._offsets[node.end_lineno - 1] + node.end_col_offset,
        )

    def segment(self, node: ast.AST) -> str:
        start, end = self.span(node)
        return self.text[start:end]

    def line_start(self, line: int) -> int:
        return self._offsets[line - 1]

    def bug(self, kind: str, start: int, end: int, after: str) -> Bug:
        line = self.text.count("\n", 0, start) + 1
        end_line = line + self.text[start:end].rstrip("\n").count("\n")
        return Bug(kind, self.name, line, end_line, start, end, self.text[start:end], after)

    def operator(self, kind: str, left: ast.AST, right: ast.AST, old: str, new: str) -> Bug | None:
        """Replace the operator written between two nodes."""
        low, high = self.span(left)[1], self.span(right)[0]
        at = self.text.find(old, low, high)
        return None if at < 0 else self.bug(kind, at, at + len(old), new)

    def replace(self, kind: str, node: ast.AST, after: str) -> Bug:
        return self.bug(kind, *self.span(node), after)


def apply(text: str, bugs: list[Bug]) -> str:
    """Return `text` with every bug in `bugs`, which must all belong to this file."""
    previous = len(text) + 1
    for bug in sorted(bugs, key=lambda b: b.start, reverse=True):
        if bug.end > previous or text[bug.start : bug.end] != bug.before:
            raise ValueError(f"cannot apply bug at {bug.file}:{bug.line}")
        text = text[: bug.start] + bug.after + text[bug.end :]
        previous = bug.start
    return text


def overlaps(a: Bug, b: Bug) -> bool:
    """True if two bugs touch the same line."""
    return a.file == b.file and a.line <= b.end_line and b.line <= a.end_line


def _changed_values(value: object) -> list[object]:
    """Plausible wrong versions of a constant."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return [value + 1, value - 1]
    if isinstance(value, float):
        return [value * 10, value / 2]
    if isinstance(value, str) and value:
        return [value.strip() if value != value.strip() and value.strip() else value[:-1]]
    return []


def _defaults(tree: ast.AST) -> list[ast.Constant]:
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if isinstance(default, ast.Constant):
                    nodes.append(default)
    return nodes


def _operators(source: _Source) -> Iterator[Bug | None]:
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Compare) and type(node.ops[0]) in _COMPARE:
            old, changes = _COMPARE[type(node.ops[0])]
            for new, kind in changes:
                yield source.operator(kind, node.left, node.comparators[0], old, new)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            old, replacements = _BINARY[type(node.op)]
            for new in replacements:
                yield source.operator("operator", node.left, node.right, old, new)
        elif isinstance(node, ast.AugAssign) and type(node.op) in (ast.Add, ast.Sub):
            old = _BINARY[type(node.op)][0] + "="
            other = "-=" if old == "+=" else "+="
            for new in (other, "="):
                yield source.operator("operator", node.target, node.value, old, new)
        elif isinstance(node, ast.BoolOp):
            old, new = _BOOLEAN[type(node.op)]
            yield source.operator("operator", node.values[0], node.values[1], old, new)


def _off_by_one(source: _Source) -> Iterator[Bug]:
    defaults = {id(node) for node in _defaults(source.tree)}
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Constant) and type(node.value) is int and id(node) not in defaults:
            for value in _changed_values(node.value):
                yield source.replace("off_by_one", node, repr(value))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and node.args
        ):
            stop = node.args[min(1, len(node.args) - 1)]
            if not isinstance(stop, ast.Constant):
                for change in (" - 1", " + 1"):
                    yield source.replace("off_by_one", stop, source.segment(stop) + change)


def _swapped_args(source: _Source) -> Iterator[Bug]:
    for node in ast.walk(source.tree):
        if not isinstance(node, ast.Call) or len(node.args) < 2:
            continue
        if isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "getattr"):
            continue
        first, second = node.args[:2]
        if isinstance(first, ast.Starred) or isinstance(second, ast.Starred):
            continue
        a, b = source.segment(first), source.segment(second)
        if a == b:
            continue
        start, end = source.span(first)[0], source.span(second)[1]
        between = source.text[source.span(first)[1] : source.span(second)[0]]
        yield source.bug("swapped_args", start, end, b + between + a)


def _deleted_line(source: _Source) -> Iterator[Bug]:
    functions = [n for n in ast.walk(source.tree) if isinstance(n, ast.FunctionDef)]
    for function in functions:
        for parent in ast.walk(function):
            for field in ("body", "orelse"):
                block = getattr(parent, field, None)
                if not isinstance(block, list) or len(block) < 2:
                    continue  # removing the only statement would not parse
                for node in block:
                    guard = (
                        isinstance(node, ast.If)
                        and not node.orelse
                        and len(node.body) == 1
                        and isinstance(node.body[0], (ast.Raise, ast.Return, ast.Continue, ast.Break))
                    )
                    call = isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    if not (guard or call or isinstance(node, (ast.Assign, ast.AugAssign))):
                        continue
                    start = source.line_start(node.lineno)
                    if source.text[start : source.span(node)[0]].strip():
                        continue  # shares its line with other code
                    end = source.line_start(node.end_lineno + 1)
                    yield source.bug("deleted_line", start, end, "")


def _broken_import(source: _Source, modules: set[str]) -> Iterator[Bug]:
    for node in ast.walk(source.tree):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            names = [node.module, node.names[0].name]
            start, end = source.span(node)
            for name in names:
                middle = len(name) // 2
                wrong = name[:middle] + name[middle + 1 :]
                at = source.text.find(name, start, end)
                if len(name) > 2 and wrong not in modules:
                    yield source.bug("broken_import", at, at + len(name), wrong)


def _wrong_default(source: _Source) -> Iterator[Bug]:
    for node in _defaults(source.tree):
        for value in _changed_values(node.value):
            yield source.replace("wrong_default", node, repr(value))


def _sabotaged_config(source: _Source) -> Iterator[Bug]:
    for statement in source.tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        keys = {
            id(key)
            for node in ast.walk(statement.value)
            if isinstance(node, ast.Dict)
            for key in node.keys
        }
        for node in ast.walk(statement.value):
            if isinstance(node, ast.Constant) and id(node) not in keys:
                for value in _changed_values(node.value):
                    yield source.replace("sabotaged_config", node, repr(value))


def candidates(sources: dict[str, str]) -> list[Bug]:
    """Every distinct single edit that still parses, in a stable order."""
    modules = {name.removesuffix(".py") for name in sources}
    found: dict[tuple[str, str], Bug] = {}
    for name in sorted(sources):
        source = _Source(name, sources[name])
        if name == SETTINGS:
            bugs = list(_sabotaged_config(source))
        else:
            bugs = [
                *_operators(source),
                *_off_by_one(source),
                *_swapped_args(source),
                *_deleted_line(source),
                *_broken_import(source, modules),
                *_wrong_default(source),
            ]
        for bug in bugs:
            if bug is None:
                continue
            changed = apply(source.text, [bug])
            try:
                ast.parse(changed)
            except SyntaxError:
                continue
            if changed != source.text:
                found.setdefault((name, changed), bug)
    return sorted(found.values(), key=lambda b: (b.file, b.start, b.end, b.after))
