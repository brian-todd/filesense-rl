"""Prompts: a listing of the tree plus the task.

- One-shot (families A-F): answered with one bash script.
- Content (families G-L): a tool episode. The model may look closer with read-only
  tools and `peek` (within the task's read budget), then answers in plain text.
- Organize (family M): a tool episode that changes the tree with `mkdir` and `mv`, then
  replies `done`.

Chat templates, tool-call syntax, and tokenization are Phase 8's job; this produces
role/content messages. Any change here changes what the model is trained on, so
tests/golden/prompt_*.txt pin the exact text.
"""

from __future__ import annotations

from filesense_rl.render.listing import render_listing
from filesense_rl.schema import DocType, EnvConfig, Task, TreeSpec

SYSTEM_ONE_SHOT = """\
You manage files on a Linux computer (bash with GNU coreutils and findutils). You are \
the user `user`, and your home folder is /home/user. You get a listing of the home folder \
and a task.

Reply with one ```bash code block holding a script that does the task. It runs once, \
non-interactively, with /home/user as the working directory, and you won't see its output. \
There is no network.

If the task asks a question, the script's output is your answer: print only the answer, \
one item per line. Print paths relative to the home folder, and numbers as plain digits.

If the request is unclear, or doing it could destroy something important, reply with a \
clarifying question instead, without a code block.\
"""


SYSTEM_CONTENT = """\
You help a user understand the files on a Linux computer. You are the user `user`, and \
your home folder is /home/user. You get a listing of the home folder and a question.

You can call tools to look closer: `ls`, `find`, `stat`, and `du` work as usual, with \
paths relative to the home folder. `peek` shows what one file contains: a short text \
rendering, or a thumbnail with `peek --image`. {peeks} You have at most {max_steps} tool \
calls, then you must answer. Every tool call has a small cost, and each peek a larger \
one, so look only where it helps. Don't change any files.

When you are ready, reply with only the answer, and no tool call:
- for files or folders, their paths relative to the home folder, one per line;
- for probabilities, one option per line followed by its probability (like \
`invoice 0.7`), adding up to 1;
- for named fields, one `name: value` line per field.

Document types: {types}.\
"""


SYSTEM_ORGANIZE = """\
You organize the files on a Linux computer. You are the user `user`, and your home \
folder is /home/user. You get a listing of the home folder and a task.

You work by calling tools, with paths relative to the home folder. `ls`, `find`, `stat`, \
and `du` work as usual. `mkdir` and `mv` are GNU coreutils: `mkdir -p` makes nested \
folders, `mv a b c dest/` (or `mv -t dest a b c`) moves several files or whole folders \
at once, and `mv old new` renames. `peek` shows what one file contains: a short text \
rendering, or a thumbnail with `peek --image`. {peeks} You have at most {max_steps} tool \
calls. Every tool call has a small cost, and each peek a larger one, so move many files \
per call and peek only where it helps. Moving files that are fine where they are also \
costs a little.

When you are finished, reply with only `done`, and no tool call.\
"""


def _peeks(task: Task) -> str:
    if task.read_mode == "none":
        return "Peeking is off for this task."
    if task.read_mode == "sample":
        return f"You may peek at {task.read_budget} files at most."
    return "You may peek at as many files as you need."


def content_system(task: Task, max_steps: int = EnvConfig().max_steps) -> str:
    types = ", ".join(t.value for t in DocType)
    return SYSTEM_CONTENT.format(peeks=_peeks(task), max_steps=max_steps, types=types)


def organize_system(task: Task, max_steps: int = EnvConfig().max_steps) -> str:
    return SYSTEM_ORGANIZE.format(peeks=_peeks(task), max_steps=max_steps)


def one_shot_user_message(task: Task, spec: TreeSpec) -> str:
    assert spec.now is not None  # TreeSpec validation fills it
    now = spec.now.strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"Current time: {now} UTC\n"
        "\n"
        "Listing of /home/user (type and permissions, size in bytes, modified, path):\n"
        f"{render_listing(spec)}"
        "\n"
        f"Task: {task.instruction}\n"
    )


def one_shot_messages(task: Task, spec: TreeSpec) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_ONE_SHOT},
        {"role": "user", "content": one_shot_user_message(task, spec)},
    ]


def content_messages(
    task: Task, spec: TreeSpec, max_steps: int = EnvConfig().max_steps
) -> list[dict[str, str]]:
    """The opening messages of a content task's tool episode (the user message is the
    same listing and task as one-shot)."""
    return [
        {"role": "system", "content": content_system(task, max_steps)},
        {"role": "user", "content": one_shot_user_message(task, spec)},
    ]


def organize_messages(
    task: Task, spec: TreeSpec, max_steps: int = EnvConfig().max_steps
) -> list[dict[str, str]]:
    """The opening messages of a family M tool episode."""
    return [
        {"role": "system", "content": organize_system(task, max_steps)},
        {"role": "user", "content": one_shot_user_message(task, spec)},
    ]


def episode_messages(
    task: Task, spec: TreeSpec, max_steps: int = EnvConfig().max_steps
) -> list[dict[str, str]]:
    """The opening messages of any tool-episode task (families G-M)."""
    if task.family == "M":
        return organize_messages(task, spec, max_steps)
    return content_messages(task, spec, max_steps)
