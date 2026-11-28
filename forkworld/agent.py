"""Tool definitions, tool-call parsing and the per-episode step logic.

The model is called in batches by the caller; an `Episode` only consumes one reply
at a time. Replies use the `<tool_call>{json}</tool_call>` format of Qwen's template.
"""

import json
import re
from dataclasses import dataclass, field

from modal.exception import SandboxFilesystemError

from forkworld.tasks import Task


def _tool(name: str, description: str, **params: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    _tool("bash", "Run a shell command in /workspace.", command="The command to run."),
    _tool("read_file", "Read a file.", path="Path relative to /workspace."),
    _tool(
        "write_file",
        "Replace a file with new content.",
        path="Path relative to /workspace.",
        content="The complete new file content.",
    ),
    _tool(
        "edit_file",
        "Replace one exact piece of text in a file and keep the rest.",
        path="Path relative to /workspace.",
        old="Text to replace, copied exactly. It must appear once.",
        new="The text to put in its place.",
    ),
    _tool("run_tests", "Run the test suite and show the output."),
    _tool("submit", "Finish the task. Call this once the tests pass."),
]
WRITE_TOOLS = frozenset({"write_file", "edit_file"})  # bash can change files too
_REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}

SYSTEM = (
    "You fix bugs in a small Python project located in /workspace. "
    "Some tests fail because of one or more bugs in the source code. "
    "Find the bugs and fix the source code. Do not edit the tests. "
    "Use one tool call per reply. When all tests pass, call submit."
)

NUDGE = "Reply with a tool call."
TEST_COMMAND = "python -m pytest -q -p no:cacheprovider --tb=short"
MAX_STEPS = 15  # model replies per episode

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, str]


def parse_tool_calls(text: str) -> tuple[list[Call], list[str]]:
    """Return the valid calls in a reply and a message for each invalid one."""
    bodies = CALL.findall(text)
    calls: list[Call] = []
    errors: list[str] = []
    if text.count("<tool_call>") > len(bodies):
        errors.append("unclosed <tool_call>")
    for body in bodies:
        try:
            data = json.loads(body)
            name, arguments = data["name"], data.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
        except (json.JSONDecodeError, KeyError, TypeError):
            errors.append("tool call is not a JSON object with a name")
            continue
        if not isinstance(name, str) or name not in _REQUIRED:
            errors.append(f"unknown tool: {name}")
        elif not isinstance(arguments, dict) or not all(
            isinstance(arguments.get(key), str) for key in _REQUIRED[name]
        ):
            errors.append(f"{name} needs string arguments: {', '.join(_REQUIRED[name])}")
        else:
            calls.append(Call(name, arguments))
    return calls, errors


def execute(world, call: Call) -> str:
    """Run one tool call other than submit and return the text shown to the model."""
    args = call.arguments
    try:
        if call.name == "write_file":
            world.write_file(args["path"], args["content"])
            return f"wrote {args['path']}"
        if call.name == "edit_file":
            if args["old"] == args["new"]:
                return "error: old and new are the same, so nothing would change"
            text = world.read_source(args["path"])
            found = text.count(args["old"]) if args["old"] else 0
            if found != 1:
                return f"error: old text appears {found} times in {args['path']}, not once"
            world.write_file(args["path"], text.replace(args["old"], args["new"]))
            return f"edited {args['path']}"
        if call.name == "read_file":
            result = world.read_file(args["path"])
        elif call.name == "bash":
            result = world.run(args["command"])
        else:
            result = world.run(TEST_COMMAND)
    # A bad path, a missing file or a folder; UnicodeDecodeError is a ValueError.
    except (ValueError, SandboxFilesystemError) as error:
        return f"error: {error}"
    return f"exit code {result.exit_code}\n{result.output}"


@dataclass
class Episode:
    task: Task
    world: object
    max_steps: int = MAX_STEPS
    system: str = SYSTEM
    messages: list[dict] = field(default_factory=list)
    turns: int = 0
    valid_turns: int = 0
    errors: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    output_tokens: int = 0
    done: str | None = None  # why the episode ended

    def __post_init__(self) -> None:
        listing = "\n".join(sorted(self.task.files))
        self.messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"Files in /workspace:\n{listing}\n\nFix the failing tests."},
        ]

    def step(self, reply: str) -> None:
        self.turns += 1
        self.messages.append({"role": "assistant", "content": reply})
        calls, errors = parse_tool_calls(reply)
        self.errors += errors
        self.valid_turns += bool(calls) and not errors
        for call in calls:
            self.tools_used.append(call.name)
            if call.name == "submit":
                self.done = "submitted"
                return
            self.messages.append({"role": "tool", "content": execute(self.world, call)})
        for error in errors:
            self.messages.append({"role": "user", "content": f"Invalid tool call: {error}"})
        if not calls and not errors:
            self.errors.append("no tool call")
            self.messages.append({"role": "user", "content": NUDGE})
        if self.turns >= self.max_steps:
            self.done = "step limit"
