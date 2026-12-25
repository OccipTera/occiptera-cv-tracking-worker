"""Rebuilding one frame's labels skips a mask that is not usable instead of decoding it (#583)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def rebuild_frame_labels(monkeypatch):
    """The function under test; the GPU-only imports of the module are stubbed."""
    for name in ("torch", "sam2", "sam2.build_sam"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setattr(sys.modules["sam2.build_sam"], "build_sam2_video_predictor", None, raising=False)
    from tracking_worker.reanchor_worker import rebuild_frame_labels as fn

    return fn


def _setup(tmp_path: Path):
    masks = tmp_path / "masks"
    masks.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (20, 10)).save(frame)
    good = np.zeros((10, 20), dtype=np.uint8)
    good[2:6, 2:6] = 255
    Image.fromarray(good).save(masks / "000000_obj1.png")
    return masks, labels, frame


def test_an_oversized_mask_is_skipped_and_the_others_are_kept(rebuild_frame_labels, tmp_path):
    masks, labels, frame = _setup(tmp_path)
    Image.new("L", (9000, 9000), 255).save(masks / "000000_obj2.png")  # 81 M pixels declared

    rebuild_frame_labels(0, frame, masks, labels, {1: 0, 2: 1})

    lines = (labels / "000000.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_an_rgba_and_a_wrong_sized_mask_are_skipped(rebuild_frame_labels, tmp_path):
    masks, labels, frame = _setup(tmp_path)
    Image.new("RGBA", (20, 10), (255, 255, 255, 255)).save(masks / "000000_obj2.png")
    Image.new("L", (40, 20), 255).save(masks / "000000_obj3.png")

    rebuild_frame_labels(0, frame, masks, labels, {1: 0, 2: 1, 3: 2})

    assert len((labels / "000000.txt").read_text(encoding="utf-8").splitlines()) == 1
