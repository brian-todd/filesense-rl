"""The one-shot prompt: a listing of the tree plus the task, answered with one bash script.

Chat templates and tokenization are Phase 8's job; this produces role/content messages.
Any change here changes what the model is trained on, so tests/golden/prompt_one_shot.txt
pins the exact text.
"""

from __future__ import annotations

from filesense_rl.render.listing import render_listing
from filesense_rl.schema import Task, TreeSpec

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
