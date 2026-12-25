"""A run for only some objects folds into the job's dataset without touching the rest.

``merge_subset`` replaces the re-tracked objects' masks, leaves every other mask
byte-for-byte, and rebuilds the label files, the objects list and the annotations
file from all the masks that are left. The contract is the design doc
(``docs/design/core-flow/README.md`` section 2): a run only ever touches the
objects it was started for.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tracking_worker.dataset_merge import merge_subset

FRAMES = 5
WIDTH, HEIGHT = 20, 10

# Every object's box on every frame, in source-video pixels (x1, y1, x2, y2).
OLD_BOXES = {
    1: (2, 2, 6, 6),
    2: (8, 2, 12, 6),
    3: (14, 2, 18, 6),
}
# The re-track of object 2 moved it: a different box on every frame.
NEW_BOX_2 = (9, 3, 13, 7)


def _mask_bytes(box: tuple[int, int, int, int]) -> bytes:
    """A binary full-frame mask (0/255) with one filled rectangle."""
    arr = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    x1, y1, x2, y2 = box
    arr[y1:y2, x1:x2] = 255
    image = Image.fromarray(arr)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_mask(directory: Path, frame: int, object_id: int, box: tuple[int, int, int, int]) -> Path:
    path = directory / f"{frame:06d}_obj{object_id}.png"
    path.write_bytes(_mask_bytes(box))
    return path


def _yolo_line(class_id: int, box: tuple[int, int, int, int]) -> str:
    """The same normalisation the merge uses, computed by hand for one frame."""
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2) / WIDTH
    cy = ((y1 + y2) / 2) / HEIGHT
    bw = (x2 - x1) / WIDTH
    bh = (y2 - y1) / HEIGHT
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _build_staged(dataset_dir: Path) -> None:
    """The job's dataset before the run: masks for all three objects plus objects.json."""
    masks = dataset_dir / "masks"
    masks.mkdir(parents=True)
    for frame in range(FRAMES):
        for object_id in (1, 2, 3):
            _write_mask(masks, frame, object_id, OLD_BOXES[object_id])
    (dataset_dir / "objects.json").write_text(
        json.dumps([
            {"object_id": 1, "class_id": 0, "class_name": "car"},
            {"object_id": 2, "class_id": 1, "class_name": "truck"},
            {"object_id": 3, "class_id": 0, "class_name": "car"},
        ], indent=2),
        encoding="utf-8",
    )


def _build_subset(subset_dir: Path) -> None:
    """What a run for object 2 alone wrote: its new masks, labels, previews and objects.json."""
    masks = subset_dir / "masks"
    masks.mkdir(parents=True)
    labels = subset_dir / "labels"
    labels.mkdir(parents=True)
    previews = subset_dir / "previews"
    previews.mkdir(parents=True)
    for frame in range(FRAMES):
        _write_mask(masks, frame, 2, NEW_BOX_2)
        (labels / f"{frame:06d}.txt").write_text(_yolo_line(1, NEW_BOX_2) + "\n", encoding="utf-8")
        # A tiny preview so the frame size can be read.
        Image.new("RGB", (WIDTH, HEIGHT), (10, 20, 30)).save(previews / f"{frame:06d}.jpg")
    (subset_dir / "objects.json").write_text(
        json.dumps([{"object_id": 2, "class_id": 1, "class_name": "truck"}], indent=2),
        encoding="utf-8",
    )


OBJECTS = [
    {"id": 1, "class_id": 0, "class_name": "car"},
    {"id": 2, "class_id": 1, "class_name": "truck"},
    {"id": 3, "class_id": 0, "class_name": "car"},
]


@pytest.fixture()
def merged(tmp_path):
    dataset_dir = tmp_path / "dataset"
    subset_dir = tmp_path / "subset"
    _build_staged(dataset_dir)
    _build_subset(subset_dir)
    before = {
        path.name: path.read_bytes()
        for path in (dataset_dir / "masks").glob("*_obj*.png")
    }
    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)
    return dataset_dir, result, before


def test_a_run_for_one_object_replaces_only_that_objects_masks(merged):
    dataset_dir, result, before = merged
    masks = dataset_dir / "masks"
    # Object 2's masks are the new ones, byte-for-byte.
    for frame in range(FRAMES):
        name = f"{frame:06d}_obj2.png"
        assert (masks / name).read_bytes() == _mask_bytes(NEW_BOX_2)
    # Objects 1 and 3 are byte-identical to before the merge.
    for object_id in (1, 3):
        for frame in range(FRAMES):
            name = f"{frame:06d}_obj{object_id}.png"
            assert (masks / name).read_bytes() == before[name]
    assert result.written_masks == FRAMES
    assert result.frame_count == FRAMES


def test_every_label_has_one_row_per_visible_object_with_the_job_class_ids(merged):
    dataset_dir, _, _ = merged
    labels = dataset_dir / "labels"
    for frame in range(FRAMES):
        lines = (labels / f"{frame:06d}.txt").read_text(encoding="utf-8").splitlines()
        # Three objects are visible on every frame: class 0 (obj 1), class 1 (obj 2), class 0 (obj 3).
        assert sorted(lines) == sorted([
            _yolo_line(0, OLD_BOXES[1]),
            _yolo_line(1, NEW_BOX_2),
            _yolo_line(0, OLD_BOXES[3]),
        ])


def test_objects_json_lists_every_object_with_refreshed_class_names(merged):
    dataset_dir, _, _ = merged
    objects = json.loads((dataset_dir / "objects.json").read_text(encoding="utf-8"))
    by_id = {o["object_id"]: o for o in objects}
    assert set(by_id) == {1, 2, 3}
    for object_id, entry in by_id.items():
        expected = next(o for o in OBJECTS if o["id"] == object_id)
        assert entry["class_id"] == expected["class_id"]
        assert entry["class_name"] == expected["class_name"]


def test_annotations_xml_has_one_image_per_frame_with_the_right_boxes(merged):
    dataset_dir, _, _ = merged
    tree = ET.parse(dataset_dir / "annotations.xml")
    images = tree.getroot().findall("image")
    assert len(images) == FRAMES
    # The pixel boxes the merge should write: objects 1 and 3 keep the old box, object 2 the new one.
    expected_boxes = {
        "car": (OLD_BOXES[1], OLD_BOXES[3]),
        "truck": (NEW_BOX_2,),
    }
    for image in images:
        boxes = image.findall("box")
        assert len(boxes) == 3
        seen: dict[str, list[tuple[int, int, int, int]]] = {}
        for box in boxes:
            coords = (int(float(box.get("xtl"))), int(float(box.get("ytl"))),
                      int(float(box.get("xbr"))), int(float(box.get("ybr"))))
            seen.setdefault(box.get("label"), []).append(coords)
        for label, coords in expected_boxes.items():
            assert sorted(seen[label]) == sorted(coords)


def test_a_frame_where_the_new_run_dropped_the_object_is_removed(merged):
    # Re-run the merge on a subset where object 2 is gone on frames 2 and 3.
    dataset_dir = merged[0]
    subset_dir = dataset_dir.parent / "subset2"
    _build_subset(subset_dir)
    for frame in (2, 3):
        (subset_dir / "masks" / f"{frame:06d}_obj2.png").unlink()
        (subset_dir / "labels" / f"{frame:06d}.txt").write_text("", encoding="utf-8")
    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)
    assert result.removed_masks == ["masks/000002_obj2.png", "masks/000003_obj2.png"]
    masks = dataset_dir / "masks"
    assert not (masks / "000002_obj2.png").exists()
    assert not (masks / "000003_obj2.png").exists()
    # The other frames of object 2 keep the new mask.
    assert (masks / "000000_obj2.png").read_bytes() == _mask_bytes(NEW_BOX_2)
    # The labels for the dropped frames no longer mention object 2 (class 1).
    for frame in (2, 3):
        lines = (dataset_dir / "labels" / f"{frame:06d}.txt").read_text(encoding="utf-8").splitlines()
        assert all(line.split()[0] != "1" for line in lines)


def test_a_mask_of_an_object_not_in_the_job_is_ignored_in_the_labels(tmp_path):
    dataset_dir = tmp_path / "dataset"
    subset_dir = tmp_path / "subset"
    _build_staged(dataset_dir)
    _build_subset(subset_dir)
    # The run also wrote a mask for object 9, which is not one of the job's objects.
    _write_mask(subset_dir / "masks", 0, 9, (1, 1, 3, 3))
    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)
    labels = (dataset_dir / "labels" / "000000.txt").read_text(encoding="utf-8").splitlines()
    # Only the three real objects appear; object 9's mask is not in the job, so no row.
    assert len(labels) == 3
    assert result.written_masks == FRAMES  # object 9 is not in subset_ids, so it is not copied


def test_a_subset_with_no_labels_returns_zero_frames_without_raising(tmp_path):
    dataset_dir = tmp_path / "dataset"
    subset_dir = tmp_path / "subset"
    _build_staged(dataset_dir)
    (subset_dir / "masks").mkdir(parents=True)
    _write_mask(subset_dir / "masks", 0, 2, NEW_BOX_2)
    # No labels/ directory at all.
    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)
    assert result.frame_count == 0
    assert result.written_masks == 1
    # Nothing was rebuilt: the old labels are untouched (there were none) and no objects.json rewrite.
    assert not (dataset_dir / "labels").exists()


def _oversized_png(path: Path) -> None:
    """A tiny file that declares far more pixels than the mask reader allows."""
    Image.new("L", (9000, 9000), 255).save(path)  # 81 M pixels, a few tens of KB on disk


def test_an_oversized_mask_is_left_out_of_the_labels_and_does_not_stop_the_merge(tmp_path):
    dataset_dir = tmp_path / "dataset"
    subset_dir = tmp_path / "subset"
    _build_staged(dataset_dir)
    _build_subset(subset_dir)
    _oversized_png(subset_dir / "masks" / "000002_obj2.png")

    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)

    assert result.frame_count == FRAMES
    labels = dataset_dir / "labels"
    frame2 = (labels / "000002.txt").read_text(encoding="utf-8").splitlines()
    assert _yolo_line(1, NEW_BOX_2) not in frame2  # the unusable mask gives no box
    assert _yolo_line(0, OLD_BOXES[1]) in frame2  # the other objects of the frame are kept
    assert _yolo_line(1, NEW_BOX_2) in (labels / "000003.txt").read_text(encoding="utf-8").splitlines()


def test_the_frame_size_comes_from_the_previews_when_the_first_mask_is_unusable(tmp_path):
    dataset_dir = tmp_path / "dataset"
    subset_dir = tmp_path / "subset"
    _build_staged(dataset_dir)
    _build_subset(subset_dir)
    for frame in range(FRAMES):
        _oversized_png(subset_dir / "masks" / f"{frame:06d}_obj2.png")

    result = merge_subset(dataset_dir, subset_dir, {2}, OBJECTS)

    assert result.frame_count == FRAMES
    assert _yolo_line(0, OLD_BOXES[1]) in (dataset_dir / "labels" / "000000.txt").read_text(encoding="utf-8")
