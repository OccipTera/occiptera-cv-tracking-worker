"""Regression tests: re-anchoring must use the same SAM 2 model as the track.

Covers the pure model-resolution logic (``common.resolve_model_config``) that
the re-anchor worker now uses, plus the fallback contract for legacy job files
that carry no ``modelId``.
"""

from common import MODEL_CONFIGS, resolve_model_config

from cvf_core.domain.models import ObjectTrack


def test_selects_large_when_requested():
    assert resolve_model_config("large") is MODEL_CONFIGS["large"]


def test_selects_tiny_when_requested():
    assert resolve_model_config("tiny") is MODEL_CONFIGS["tiny"]


def test_selects_base_plus_when_requested():
    assert resolve_model_config("base_plus") is MODEL_CONFIGS["base_plus"]


def test_defaults_to_base_plus_when_missing():
    # Legacy job files / argv without a model id.
    assert resolve_model_config(None) is MODEL_CONFIGS["base_plus"]


def test_defaults_to_base_plus_when_empty():
    assert resolve_model_config("") is MODEL_CONFIGS["base_plus"]


def test_falls_back_to_base_plus_for_unknown_model():
    assert resolve_model_config("does-not-exist") is MODEL_CONFIGS["base_plus"]


def test_object_track_round_trips_additional_frame_prompts():
    track = ObjectTrack.from_dict({
        "object_id": 1,
        "class_id": 0,
        "class_name": "player",
        "start_frame": 0,
        "initial_bbox": {"x1": 1, "y1": 2, "x2": 10, "y2": 20},
        "reanchors": [
            {"frame": 30, "bbox": {"x1": 5, "y1": 6, "x2": 15, "y2": 16}},
        ],
    })

    assert track.to_dict()["reanchors"] == [
        {"frame": 30, "bbox": {"x1": 5.0, "y1": 6.0, "x2": 15.0, "y2": 16.0}},
    ]


# --- D4: the dataset dir (argv[12]) must be honoured with or without a model id ---

from pathlib import Path

from common import resolve_reanchor_output_dir


def _argv(n_extra: int) -> list[str]:
    base = ["w", "frames", "o.json", "c.json", "1", "0", "5", "9", "1", "2", "3", "4"]
    extra = ["/data/dataset", "large"][:n_extra]
    return base + extra


def test_output_dir_used_when_only_dataset_dir_passed():
    assert resolve_reanchor_output_dir(_argv(1), "/tmp/frames") == Path("/data/dataset")


def test_output_dir_used_when_model_id_also_passed():
    # The service always passes both (len(argv) == 14); this used to fall back
    # to the scratch dir, so the re-anchor changed nothing.
    assert resolve_reanchor_output_dir(_argv(2), "/tmp/frames") == Path("/data/dataset")


def test_output_dir_falls_back_to_scratch_without_it():
    assert resolve_reanchor_output_dir(_argv(0), "/tmp/frames") == Path("/tmp/frames/dataset")
