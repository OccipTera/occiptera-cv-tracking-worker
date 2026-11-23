"""Regression tests for the pure dataset-output helpers in the SAM 2 workers.

Covers the YOLO label contract (normalization + row formatting) and the GAP
visibility rule that decides which objects appear on which frames. These are
the dataset-integrity primitives the quality check and downstream training
rely on.
"""

import numpy as np
import pytest
from common import (
    bbox_to_yolo,
    canonicalize_class_names,
    format_yolo_line,
    mask_to_bbox,
    object_prompts_for_chunk,
    object_visible_at_frame,
    resolve_object_start_frames,
)


def test_bbox_to_yolo_normalizes_center_and_size():
    # bbox (x1, y1, x2, y2) = (100, 50, 300, 150) in a 1920x1080 frame.
    cx, cy, bw, bh = bbox_to_yolo((100, 50, 300, 150), 1920, 1080)
    assert cx == 200 / 1920
    assert cy == 100 / 1080
    assert bw == 200 / 1920
    assert bh == 100 / 1080


def test_bbox_to_yolo_full_frame_is_1x1_centered():
    cx, cy, bw, bh = bbox_to_yolo((0, 0, 1920, 1080), 1920, 1080)
    assert cx == 0.5
    assert cy == 0.5
    assert bw == 1.0
    assert bh == 1.0


def test_mask_to_bbox_returns_tight_bounds():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 1
    # (x1, y1, x2, y2) where x2/y2 are exclusive (max + 1).
    assert mask_to_bbox(mask) == (3, 2, 7, 5)


def test_mask_to_bbox_empty_mask_returns_none():
    mask = np.zeros((10, 10), dtype=np.uint8)
    assert mask_to_bbox(mask) is None


def test_format_yolo_line_layout_and_precision():
    line = format_yolo_line(3, (0.5, 0.25, 0.1, 0.2))
    assert line == "3 0.500000 0.250000 0.100000 0.200000"


def test_format_yolo_line_round_trips_with_bbox_to_yolo():
    yolo = bbox_to_yolo((100, 50, 300, 150), 1920, 1080)
    line = format_yolo_line(1, yolo)
    parts = line.split()
    assert parts[0] == "1"
    assert len(parts) == 5
    # Parsed floats recover the normalized values to 6 dp.
    assert [float(v) for v in parts[1:]] == [round(v, 6) for v in yolo]


def test_object_visible_at_frame_gap_rule():
    start_frames = {0: 0, 1: 10}
    # Object 0 is visible from frame 0; object 1 only from frame 10.
    assert object_visible_at_frame(0, start_frames, 0) is True
    assert object_visible_at_frame(9, start_frames, 1) is False
    assert object_visible_at_frame(10, start_frames, 1) is True
    assert object_visible_at_frame(100, start_frames, 1) is True


def test_object_visible_at_frame_defaults_to_zero_when_absent():
    # An object not in the map is treated as visible from frame 0.
    assert object_visible_at_frame(0, {}, 5) is True
    assert object_visible_at_frame(50, {}, 5) is True


def test_resolve_object_start_frames_prefers_start_frame_over_start_time():
    # start_frame is authoritative: even when start_time disagrees (fps-guess
    # divergence), the UI-drawn frame wins.
    objects = [
        {"id": 0, "start_frame": 10, "start_time": 0.5},   # 0.5 * 30 = 15, but 10 wins
        {"id": 1, "start_frame": 40, "start_time": 1.0},   # 1.0 * 30 = 30, but 40 wins
    ]
    assert resolve_object_start_frames(objects, 30.0, 100) == {0: 10, 1: 40}


def test_resolve_object_start_frames_falls_back_to_start_time():
    # Older payloads without start_frame derive the seed frame from start_time * fps.
    objects = [
        {"id": 0, "start_time": 0.5},   # 0.5 * 30 = 15
        {"id": 1, "start_time": 1.0},   # 1.0 * 30 = 30
    ]
    assert resolve_object_start_frames(objects, 30.0, 100) == {0: 15, 1: 30}


def test_resolve_object_start_frames_defaults_to_zero_when_both_missing():
    objects = [{"id": 0}]
    assert resolve_object_start_frames(objects, 30.0, 100) == {0: 0}


def test_resolve_object_start_frames_rejects_out_of_range_frames():
    objects = [
        {"id": 0, "start_frame": -1},
        {"id": 1, "start_frame": 100},  # total_frames == 100, valid range 0-99
    ]
    with pytest.raises(ValueError, match="outside the video"):
        resolve_object_start_frames(objects, 30.0, 100)
    with pytest.raises(ValueError, match="outside the video"):
        resolve_object_start_frames([{"id": 1, "start_frame": 100}], 30.0, 100)


def test_object_prompts_for_chunk_includes_initial_and_additional_frame_boxes():
    objects = [
        {
            "id": 1,
            "class_id": 0,
            "box": [1, 2, 3, 4],
            "reanchors": [{"frame": 15, "box": [5, 6, 7, 8]}],
        },
        {"id": 2, "class_id": 0, "box": [10, 20, 30, 40], "reanchors": []},
    ]
    prompts = object_prompts_for_chunk(
        objects,
        object_start_frames={1: 3, 2: 12},
        current_boxes={1: [2, 3, 4, 5], 2: [10, 20, 30, 40]},
        chunk_start=0,
        chunk_end=20,
    )

    assert prompts == [
        (1, 3, [1, 2, 3, 4]),
        (2, 12, [10, 20, 30, 40]),
        (1, 15, [5, 6, 7, 8]),
    ]


def test_multiple_object_ids_keep_one_class_label_mapping():
    class_names = canonicalize_class_names({
        0: "player",
        1: "player",
        2: "Player",
        3: "enemy",
    })
    assert class_names == {
        0: "player",
        1: "player",
        2: "player",
        3: "enemy",
    }
    assert list(dict.fromkeys(class_names.values())) == ["player", "enemy"]


def test_object_prompts_for_later_chunk_resumes_at_boundary_and_applies_in_chunk_anchor():
    objects = [
        {
            "id": 1,
            "box": [1, 2, 3, 4],
            "reanchors": [{"frame": 25, "box": [5, 6, 7, 8]}],
        },
    ]
    prompts = object_prompts_for_chunk(
        objects,
        object_start_frames={1: 3},
        current_boxes={1: [9, 10, 11, 12]},
        chunk_start=20,
        chunk_end=40,
    )

    assert prompts == [
        (1, 0, [9, 10, 11, 12]),
        (1, 5, [5, 6, 7, 8]),
    ]


def test_resolve_object_start_frames_validates_additional_prompt_frames():
    with pytest.raises(ValueError, match="reanchor frame 2"):
        resolve_object_start_frames(
            [{"id": 1, "start_frame": 5, "reanchors": [{"frame": 2, "box": [0, 0, 1, 1]}]}],
            30.0,
            100,
        )


def test_resolve_object_start_frames_rejects_reanchor_at_start_frame():
    """D1: a reanchor at the same frame as the initial box is redundant and must be rejected."""
    with pytest.raises(ValueError, match="strictly after its start frame"):
        resolve_object_start_frames(
            [{"id": 1, "start_frame": 5, "reanchors": [{"frame": 5, "box": [0, 0, 1, 1]}]}],
            30.0,
            100,
        )


def test_reanchor_request_items_cover_batches_and_older_single_requests():
    from tracking_worker.handlers.reanchor import request_items

    batch = {"items": [{"object_id": 1, "class_id": 0, "start_frame": 3, "bbox": {}},
                       {"object_id": 2, "class_id": 1, "start_frame": 9, "bbox": {}}]}
    assert [i["object_id"] for i in request_items(batch)] == [1, 2]
    single = {"object_id": 7, "class_id": 2, "start_frame": 4, "bbox": {"x1": 1}}
    assert request_items(single) == [{"object_id": 7, "class_id": 2, "start_frame": 4, "bbox": {"x1": 1}}]
