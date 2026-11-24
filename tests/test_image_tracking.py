"""The tracking image build files agree with the code they package (plan 10)."""

import re
from pathlib import Path

from cvf_core.domain.catalog import load_catalog

ROOT = Path(__file__).resolve().parents[1]


def _dockerfile() -> Path:
    # The repository root in both layouts: the monorepo's backend/Dockerfile.tracking and the repository's Dockerfile.
    return ROOT / "Dockerfile" if (ROOT / "Dockerfile").is_file() else ROOT.parents[1] / "Dockerfile.tracking"


def _arg(name: str) -> str:
    match = re.search(rf"^ARG {name}=(\S+)$", _dockerfile().read_text(encoding="utf-8"), re.M)
    assert match, f"{_dockerfile().name} has no ARG {name}"
    return match.group(1)


def test_the_tracking_image_bakes_in_exactly_the_default_catalog_checkpoint():
    default = load_catalog().default_tracking_model
    assert _arg("SAM2_CHECKPOINT_NAME") == default.checkpoint
    assert _arg("SAM2_CHECKPOINT_URL") == default.url
    assert _arg("SAM2_CHECKPOINT_SHA256") == default.sha256


def test_every_tracking_model_can_be_downloaded_and_verified():
    for model in load_catalog().tracking_models:
        assert model.url.startswith("https://"), model.id
        assert len(model.sha256) == 64, model.id


def test_the_tracking_image_runs_as_an_unprivileged_user():
    text = _dockerfile().read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", "the tracking Dockerfile must end as a non-root user"


def test_the_tracking_image_does_not_ship_the_cuda_toolkit():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "nvidia/cuda" not in text and "build-essential" not in text
