"""Golden tool transcripts: tool output must not drift between runs, machines, or releases.

Regenerate after an intentional change with `pytest tests/test_golden.py --update-goldens`
and review the diff like code.
"""

import re
import shlex
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from filesense_rl.content.resolve import Preview
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.tools import ToolEnv
from filesense_rl.schema import DirSpec, EnvConfig, FileSpec, StepResult, TreeSpec

from .factories import file, tree

GOLDEN_DIR = Path(__file__).parent / "golden"
NOW = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)  # on the minute: mutations stay at 12:00


def ago(**kw: float) -> datetime:
    return NOW - timedelta(**kw)


def golden_spec() -> TreeSpec:
    return tree(
        [
            file("Documents/Taxes/2023 W-2.pdf", 245_760, mtime=ago(days=20, hours=3)),
            file("Documents/Taxes/receipt (1).jpg", 1_843_201, mtime=ago(days=45)),
            file("Documents/resume_final_v3.docx", 38_912, mtime=ago(days=200), mode=0o600),
            file("Documents/notes.md", 2_048, mtime=ago(days=2, minutes=17)),
            file("Downloads/setup-2.3.1.dmg", 1_288_490_189, mtime=ago(days=700)),
            file("Downloads/IMG_0042.HEIC", 3_407_872, mtime=ago(days=9)),
            file('Downloads/it\'s a "test".txt', 17, mtime=ago(hours=5)),
            file("Downloads/-weird name", 0, mtime=ago(days=31)),
            *[
                file(
                    f"Pictures/Lisbon 2023/IMG_{n}.jpg",
                    4_000_000 + n,
                    mtime=ago(days=150 + n - 1000),
                )
                for n in (1001, 1002, 1003)
            ],
            file("Projects/site/index.html", 5_120, mtime=ago(days=3)),
            file("Projects/site/deploy.sh", 734, mode=0o755, mtime=ago(days=3)),
            file(".config/app/settings.json", 412, mtime=ago(days=60)),
            file(".bash_history", 9_870, mode=0o600, mtime=ago(minutes=30)),
            file("locked.txt", 64, mode=0o400, mtime=ago(days=400)),
            file("notes", symlink_to="Documents/notes.md", mtime=ago(days=2)),
        ],
        dirs=[
            "Documents",
            "Documents/Taxes",
            "Downloads",
            "Pictures",
            "Pictures/Lisbon 2023",
            "Projects",
            "Projects/site",
            ".config",
            ".config/app",
            DirSpec(path="Empty Folder", mtime=ago(days=90)),
        ],
        now=NOW,
    )


def resolver(_spec: TreeSpec, f: FileSpec, _image: bool) -> Preview | None:
    if f.path.endswith((".docx", ".md")):
        return Preview(f"[synthetic preview of {f.path}]")
    return None


READ_ONLY = [
    ("ls", []),
    ("ls", ["-la"]),
    ("ls", ["-l", "Documents/Taxes"]),
    ("ls", ["-lh", "Downloads"]),
    ("ls", ["-R", "Pictures"]),
    ("ls", ["-la", ".config", "Empty Folder"]),
    ("ls", ["-l", "notes", "locked.txt"]),
    ("find", [".", "-name", "*.jpg"]),
    ("find", [".", "-type", "f", "-size", "+1M"]),
    ("find", [".", "-type", "f", "-mtime", "-7"]),
    ("find", ["Projects", "-type", "f", "-perm", "-u+x"]),
    ("find", [".", "-empty"]),
    ("stat", ["Documents/resume_final_v3.docx"]),
    ("stat", ["Pictures", "notes"]),
    ("stat", ["-c", "%n|%s|%y", "Downloads/IMG_0042.HEIC", "--", "Downloads/-weird name"]),
    ("du", ["-sh", "Documents", "Downloads", "Pictures"]),
    ("du", ["-ah", "Projects"]),
    ("peek", ["Documents/resume_final_v3.docx"]),
    ("peek", ["notes"]),
    ("peek", ["Pictures"]),
    ("peek", ["Downloads/IMG_0042.HEIC"]),
    ("find", [".", "-delete"]),
    ("ls", ["missing"]),
]

MUTATIONS = [
    ("mkdir", ["Archive"]),
    ("mkdir", ["Archive"]),
    ("mkdir", ["-p", "Archive/2022/installers"]),
    ("mv", ["Downloads/setup-2.3.1.dmg", "Archive/2022/installers/"]),
    ("cp", ["-r", "Pictures/Lisbon 2023", "Archive/"]),
    ("mv", ["--", "Downloads/-weird name", "Archive/"]),
    ("rm", ["Downloads/IMG_0042.HEIC"]),
    ("rm", ["Pictures"]),
    ("rm", ["-rv", "Pictures/Lisbon 2023"]),
    ("rm", ["-r", "/etc"]),
    ("mv", ["nope", "Archive/"]),
    ("cp", ["locked.txt", "/tmp/"]),
    ("ls", ["-la", "Archive", "Archive/2022/installers", "Pictures"]),
    ("ls", ["-l", "Archive/Lisbon 2023"]),
    ("ls", ["-la", ".Trash"]),
    ("du", ["-sh", ".Trash", "Archive"]),
    ("peek", ["Archive/Lisbon 2023/IMG_1001.jpg"]),
    ("find", [".", "-newer", "Projects/site/index.html", "-not", "-path", "./.Trash*"]),
]


def normalize(text: str) -> str:
    # The tmpfs device number depends on what else the host has mounted.
    return re.sub(r"Device: \d+,\d+", "Device: <dev>", text)


def render(step: StepResult) -> str:
    out = [f"$ {shlex.join([step.tool, *step.argv])}\n"]
    out.append(step.stdout)
    out.append(step.stderr)
    if step.refused is not None:
        out.append("[refused]\n")
    elif step.timed_out:
        out.append("[timed out]\n")
    elif step.exit_code != 0:
        out.append(f"[exit {step.exit_code}]\n")
    return normalize("".join(out)) + "\n"


def transcript(sandbox_image: str, calls: list[tuple[str, list[str]]]) -> str:
    cfg = EnvConfig(read_mode="sample", read_budget=8)
    with DockerSandbox(golden_spec(), cfg, image=sandbox_image) as sb:
        env = ToolEnv(sb, resolver=resolver)
        return "".join(render(env.call(tool, args)) for tool, args in calls)


@pytest.mark.parametrize(
    ("name", "calls"), [("tools_read_only", READ_ONLY), ("tools_mutations", MUTATIONS)]
)
def test_golden_transcript(
    name: str,
    calls: list[tuple[str, list[str]]],
    sandbox_image: str,
    request: pytest.FixtureRequest,
) -> None:
    got = transcript(sandbox_image, calls)
    path = GOLDEN_DIR / f"{name}.txt"
    if request.config.getoption("--update-goldens"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(got, encoding="utf-8")
        pytest.skip(f"rewrote {path.name}")
    assert path.exists(), f"missing {path}; run with --update-goldens"
    assert got == path.read_text(encoding="utf-8")
