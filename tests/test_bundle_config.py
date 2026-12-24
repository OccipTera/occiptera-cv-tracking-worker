"""The bundle's pins agree with the container image's (drift between the two would make the cloud and a user's machine run different stacks)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return yaml.safe_load((ROOT / "bundle.yaml").read_text(encoding="utf-8"))


def _pins(text: str) -> dict[str, str]:
    found = {}
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)==([0-9][0-9A-Za-z.+!_-]*)", line)
        if match:
            found[match.group(1).lower().replace("_", "-")] = match.group(2)
    return found


def test_the_torch_pins_are_the_images_pins():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    torch = _config()["torch"]
    assert f"torch=={torch['version']}" in dockerfile
    assert f"torchvision=={torch['vision']}" in dockerfile


def test_every_package_the_image_pins_has_the_same_version_in_the_bundle():
    image = _pins((ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\n", " ").replace("    ", "\n")) | _pins(
        (ROOT / "requirements_worker.txt").read_text(encoding="utf-8")
    )
    bundle = _pins((ROOT / "bundle.lock.txt").read_text(encoding="utf-8"))
    image.pop("torch", None)
    image.pop("torchvision", None)
    assert image, "the image pins were not read"
    for name, version in image.items():
        assert bundle.get(name) == version, f"{name}: image {version}, bundle {bundle.get(name)}"


def test_sam2_is_the_commit_the_image_uses():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ref = re.search(r"SAM2_GIT_REF=([0-9a-f]{40})", dockerfile).group(1)
    assert f"sam2.git@{ref}" in (ROOT / "bundle.lock.txt").read_text(encoding="utf-8")


def test_the_bundle_ships_only_the_workers_packages_and_the_shared_core():
    assert _config()["codePackages"] == ["tracking_worker", "cvf_core"]
