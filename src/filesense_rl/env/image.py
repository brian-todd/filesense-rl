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


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    r = subprocess.run(["docker", "info"], capture_output=True, check=False)
    return r.returncode == 0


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
        subprocess.run(cmd, check=True, capture_output=quiet)
    return tag


def ensure_image() -> str:
    """The current image's tag, building it if needed."""
    tag = image_tag()
    return tag if image_exists(tag) else build_image()
