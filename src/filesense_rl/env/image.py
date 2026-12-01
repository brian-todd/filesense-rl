"""Build and locate the sandbox Docker image."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from filesense_rl.fs import diskops

SANDBOX_DIR = Path(__file__).parent / "sandbox"
IMAGE_REPO = "filesense-sandbox"

# Build-context name -> source file. Everything that ends up in the image.
CONTEXT_FILES: dict[str, Path] = {
    "Dockerfile": SANDBOX_DIR / "Dockerfile",
    "shim.c": SANDBOX_DIR / "shim.c",
    "helper.py": SANDBOX_DIR / "helper.py",
    "cp-wrapper.sh": SANDBOX_DIR / "cp-wrapper.sh",
    "diskops.py": Path(diskops.__file__),
}


def image_tag() -> str:
    """Content-addressed tag: any change to an image input yields a new tag."""
    h = hashlib.sha256()
    for name in sorted(CONTEXT_FILES):
        h.update(name.encode() + b"\0" + CONTEXT_FILES[name].read_bytes() + b"\0")
    return f"{IMAGE_REPO}:{h.hexdigest()[:12]}"


class DockerError(RuntimeError):
    """Docker can't be used, or the image didn't build; the message says why."""


def docker_problem() -> str | None:
    """Why Docker can't be used here (None if it can): not installed, no daemon, or no
    permission on its socket."""
    if shutil.which("docker") is None:
        return "docker is not installed"
    r = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if r.returncode == 0:
        return None
    err = (r.stderr or r.stdout).strip().splitlines()
    msg = err[-1] if err else f"docker info exited {r.returncode}"
    if "permission denied" in msg.lower():
        msg += " (add yourself to the docker group, then log out and in again)"
    return msg


def docker_available() -> bool:
    return docker_problem() is None


def image_exists(tag: str) -> bool:
    r = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, check=False)
    return r.returncode == 0


def build_image(*, quiet: bool = True) -> str:
    """Build the image (pulls the pinned base on first use). Returns its tag."""
    tag = image_tag()
    with tempfile.TemporaryDirectory(prefix="filesense-build-") as ctx:
        for name, src in CONTEXT_FILES.items():
            shutil.copyfile(src, Path(ctx) / name)
        cmd = ["docker", "build", "-t", tag, ctx]
        if quiet:
            cmd.insert(2, "-q")
        r = subprocess.run(cmd, capture_output=quiet, text=True, check=False)
        if r.returncode != 0:
            tail = "\n".join((r.stderr or "").strip().splitlines()[-20:])
            raise DockerError(
                f"building {tag} failed (exit {r.returncode})" + (f":\n{tail}" if tail else "")
            )
    return tag


def ensure_image() -> str:
    """The current image's tag, building it if needed. If Docker itself is unusable,
    says so (DockerError) rather than trying a build that can only fail."""
    tag = image_tag()
    if image_exists(tag):
        return tag
    problem = docker_problem()
    if problem is not None:
        raise DockerError(f"Docker is not usable: {problem}")
    return build_image()
