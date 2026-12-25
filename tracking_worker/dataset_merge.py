"""Merge the masks of a few re-tracked objects into the job's existing dataset.

A tracking run for only some objects ("changed" scope) produces a small dataset of its own: masks, labels and
previews for those objects alone. This module folds it into the job's dataset: the old masks of those objects are
replaced, the other objects' masks are left exactly as they are, and every frame's label file, the objects list and
the annotations file are rebuilt from all the masks. Nothing here needs the GPU, SAM 2 or the network; the handler
stages the files and publishes the result.
"""

from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from cvf_core.domain.mask_io import read_mask_size
from cvf_core.domain.overrides import _mask_bbox, _yolo_line

_MASK_NAME = re.compile(r"^(\d{6})_obj(\d+)\.png$")


@dataclass
class MergeResult:
    frame_count: int = 0
    # Masks of the re-tracked objects that the new run did not write again (frames where the object is gone now).
    # They are gone from the staged copy; the caller deletes them from storage too.
    removed_masks: list[str] = field(default_factory=list)
    written_masks: int = 0


def _frame_size(subset_dir: Path, masks_dir: Path) -> tuple[int, int] | None:
    first = next(iter(sorted(masks_dir.glob("*.png"))), None) if masks_dir.is_dir() else None
    if first is not None:
        size = read_mask_size(first)  # bounded: PNG only, mode and pixel cap checked from the header
        if size is not None:
            return size
    previews = subset_dir / "previews"
    first = next(iter(sorted(previews.glob("*.jpg"))), None) if previews.is_dir() else None
    if first is not None:
        try:
            with Image.open(first) as image:
                return image.size
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
    return None


def _write_annotations_xml(
    dataset_dir: Path, task_name: str, frame_count: int, size: tuple[int, int],
    boxes: dict[int, list[tuple[int, tuple[int, int, int, int]]]], class_names: dict[int, str],
) -> None:
    """The CVAT 1.1 image-task file, in the same shape the tracking worker writes."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(task, "name").text = task_name
    labels = ET.SubElement(task, "labels")
    for name in dict.fromkeys(class_names[k] for k in sorted(class_names)):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        ET.SubElement(label, "color").text = "#ff0000"
        ET.SubElement(label, "type").text = "rectangle"
        ET.SubElement(label, "attributes")
    width, height = size
    for frame in range(frame_count):
        image = ET.SubElement(root, "image", {
            "id": str(frame), "name": f"frame_{frame:06d}.jpg", "width": str(width), "height": str(height),
        })
        for class_id, (x1, y1, x2, y2) in boxes.get(frame, []):
            ET.SubElement(image, "box", {
                "label": class_names.get(class_id, f"class_{class_id}"), "source": "auto", "occluded": "0",
                "xtl": f"{x1:.2f}", "ytl": f"{y1:.2f}", "xbr": f"{x2:.2f}", "ybr": f"{y2:.2f}", "z_order": "0",
            })
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(dataset_dir / "annotations.xml", encoding="utf-8", xml_declaration=True)


def _merged_objects(dataset_dir: Path, subset_dir: Path, subset_ids: set[int], objects: list[dict[str, Any]]) -> list[dict]:
    """objects.json after the merge: the new entries for the re-tracked objects, the old ones for the rest, classes refreshed."""
    def load(path: Path) -> list[dict]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    old = {int(item["object_id"]): item for item in load(dataset_dir / "objects.json") if "object_id" in item}
    new = {int(item["object_id"]): item for item in load(subset_dir / "objects.json") if "object_id" in item}
    merged: list[dict] = []
    for obj in sorted(objects, key=lambda o: int(o["id"])):
        object_id = int(obj["id"])
        entry = dict(new.get(object_id) if object_id in subset_ids and object_id in new else old.get(object_id, new.get(object_id, {})))
        entry.update({
            "object_id": object_id, "class_id": int(obj["class_id"]),
            "class_name": str(obj.get("class_name") or entry.get("class_name") or f"class_{obj['class_id']}"),
        })
        merged.append(entry)
    return merged


def merge_subset(dataset_dir: Path, subset_dir: Path, subset_ids: set[int], objects: list[dict[str, Any]]) -> MergeResult:
    """Fold the run in ``subset_dir`` into the staged dataset in ``dataset_dir``.

    ``objects`` is every object of the job, as ``{"id", "class_id", "class_name"}``: masks of objects not listed (deleted
    ones) are ignored when labels are rebuilt. The staged dataset must hold every object's masks and ``objects.json``.
    """
    masks_dir = dataset_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    result = MergeResult()

    old_names = {
        path.name for path in masks_dir.glob("*_obj*.png")
        if (m := _MASK_NAME.match(path.name)) and int(m.group(2)) in subset_ids
    }
    for name in old_names:
        (masks_dir / name).unlink()
    new_names: set[str] = set()
    for path in sorted((subset_dir / "masks").glob("*_obj*.png")):
        match = _MASK_NAME.match(path.name)
        if match is None or int(match.group(2)) not in subset_ids:
            continue
        shutil.copy2(path, masks_dir / path.name)
        new_names.add(path.name)
    result.written_masks = len(new_names)
    result.removed_masks = sorted(f"masks/{name}" for name in old_names - new_names)

    labels_in_subset = list((subset_dir / "labels").glob("*.txt")) if (subset_dir / "labels").is_dir() else []
    result.frame_count = len(labels_in_subset)
    if result.frame_count == 0:
        return result

    size = _frame_size(subset_dir, masks_dir)
    class_of = {int(o["id"]): int(o["class_id"]) for o in objects}
    class_names = {int(o["class_id"]): str(o.get("class_name") or f"class_{o['class_id']}") for o in objects}

    boxes: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for path in sorted(masks_dir.glob("*_obj*.png")):
        match = _MASK_NAME.match(path.name)
        if match is None or int(match.group(2)) not in class_of:
            continue
        bbox = _mask_bbox(path)
        if bbox is None:
            continue
        boxes.setdefault(int(match.group(1)), []).append((class_of[int(match.group(2))], bbox))

    if size is None:
        raise RuntimeError("The frame size could not be read from the new masks or previews.")
    labels_dir = dataset_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(result.frame_count):
        lines = [_yolo_line(class_id, tuple(map(float, bbox)), size[0], size[1]) for class_id, bbox in boxes.get(frame, [])]
        (labels_dir / f"{frame:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    (dataset_dir / "objects.json").write_text(
        json.dumps(_merged_objects(dataset_dir, subset_dir, subset_ids, objects), indent=2), encoding="utf-8"
    )
    _write_annotations_xml(dataset_dir, dataset_dir.parent.name, result.frame_count, size, boxes, class_names)
    return result
