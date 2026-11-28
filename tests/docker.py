"""Getting the sandbox image in tests."""

import pytest

from filesense_rl.env.image import docker_available, ensure_image


def require_image(required: bool) -> str:
    """The sandbox image, built if needed. Without Docker: fail if `required`, else skip."""
    if not docker_available():
        if required:
            pytest.fail("Docker is required for this run but not available")
        pytest.skip("Docker is not available")
    return ensure_image()
