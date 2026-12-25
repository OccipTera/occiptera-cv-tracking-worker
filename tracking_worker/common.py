"""Shared constants and helpers used by the SAM2 Docker worker entry points."""

import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from cvf_core.domain.catalog import load_catalog
from cvf_core.worker.envconfig import env_str
from tracking_worker.checkpoints import ensure_checkpoint

# Where the SAM 2 checkout lives in the container image. A runtime bundle on a user's machine has SAM 2 installed as a package and no such folder.
SAM2_ROOT = env_str("SAM2_ROOT", "/opt/sam2")
CHECKPOINT_DIR = env_str("SAM2_CHECKPOINT_DIR", f"{SAM2_ROOT}/checkpoints")

# Map model IDs to checkpoint files and config paths (the list lives in occiplab_api/catalog.yaml).
MODEL_CONFIGS = {
    model.id: {
        "checkpoint": f"{CHECKPOINT_DIR}/{model.checkpoint}",
        "config": model.config,
        "url": model.url,
        "sha256": model.sha256,
    }
    for model in load_catalog().tracking_models
}
DEFAULT_MODEL_ID = load_catalog().default_tracking_model.id

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# JPEG quality of the review pictures (`previews/{frame}.jpg`) of new runs. 85 is about half the size of 95 and the
# difference is not visible under the drawn masks; `SAM2_PREVIEW_JPEG_QUALITY` overrides it. Pictures already stored keep theirs.
PREVIEW_JPEG_QUALITY = 85


def prepare_checkpoint(model_config):
    """Make sure the model's checkpoint file is on disk (download and verify it if not); returns its path."""
    return ensure_checkpoint(model_config["checkpoint"], model_config.get("url", ""), model_config.get("sha256", ""))


def resolve_model_config(model_id):
    """Map a model id to its checkpoint/config entry.

    Falls back to ``base_plus`` for missing or unknown ids so a legacy or
    malformed job file still runs instead of crashing.
    """
    return MODEL_CONFIGS.get(model_id or DEFAULT_MODEL_ID, MODEL_CONFIGS[DEFAULT_MODEL_ID])


def configure_cuda_math():
    """Enable TF32 matmuls on Ampere and newer (a free speed-up; no-op elsewhere)."""
    from tracking_worker.gpu_tuning import tf32_enabled

    if torch.cuda.is_available() and tf32_enabled(torch.cuda.get_device_capability()):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _autocast_dtype_name():
    from cvf_core.worker.envconfig import env_str
    from tracking_worker.gpu_tuning import autocast_dtype

    capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    return autocast_dtype(capability, env_str("SAM2_AUTOCAST_DTYPE", "auto"))


def sam2_autocast(device):
    """Context manager for SAM 2 inference dtypes.

    The pinned SAM 2 ref stores mask-memory features in bfloat16
    (``sam2_video_predictor.py`` casts ``maskmem_features`` to
    ``torch.bfloat16``), while the checkpoint loads as float32. Without
    autocast, the first memory-attention cross-attention after the prompt
    frame feeds bfloat16 memory into the float32 ``v_proj`` Linear layer
    and crashes with ``mat1 and mat2 must have the same dtype, but got
    BFloat16 and Float``. Upstream SAM 2 runs inference under
    ``torch.autocast("cuda", torch.bfloat16)`` (see its ``benchmark.py``);
    doing the same keeps input, memory and weights in one dtype and halves
    VRAM. On CPU there is no bfloat16 memory path, so plain float32 is used.
    """
    if device == "cuda" and _autocast_dtype_name() == "fp16":
        # Turing/Volta have no fast bfloat16; SAM2_AUTOCAST_DTYPE=auto picks fp16 there.
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_classes(classes_json) -> dict[int, str]:
    ##Load the class-id -> name manifest written by the GUI (see session.py),
    ##so workers never rely on a hardcoded class list

    with open(classes_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {int(class_id): name for class_id, name in data.items()}


def canonicalize_class_names(class_names: dict[int, str]) -> dict[int, str]:
    """Map each class ID to one unique label name.

    Legacy jobs can contain multiple class IDs for the same label. Keep those
    aliases pointed at one canonical label so the annotations receive unique
    names.
    """
    canonical_by_key = {}
    names_by_id = {}
    for class_id in sorted(class_names):
        name = str(class_names[class_id]).strip() or f"class_{class_id}"
        key = name.casefold()
        canonical_by_key.setdefault(key, name)
        names_by_id[class_id] = canonical_by_key[key]
    return names_by_id


def get_frames(frames_dir) -> list[Path]:
    """Return numerically-named image frames in a directory, sorted by frame index."""

    frames = []

    for path in Path(frames_dir).iterdir():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        try:
            int(path.stem)
        except ValueError:
            continue

        frames.append(path)

    frames.sort(key=lambda p: int(p.stem))

    return frames


def mask_to_bbox(mask):
    # any() per axis: memory is the mask itself, not two int64 arrays of every foreground pixel.
    foreground = mask > 0
    xs = np.flatnonzero(foreground.any(axis=0))
    if xs.size == 0:
        return None
    ys = np.flatnonzero(foreground.any(axis=1))

    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


def bbox_to_yolo(bbox, width, height):
    x1, y1, x2, y2 = bbox

    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    return (cx, cy, bw, bh)


def format_yolo_line(class_id, yolo):
    """Format one YOLO label row: ``<class_id> <cx> <cy> <bw> <bh>`` (6 dp)."""
    cx, cy, bw, bh = yolo
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def object_visible_at_frame(frame_idx, object_start_frames, obj_id):
    """GAP rule: an object only appears from its start frame onward.

    Objects absent from ``object_start_frames`` default to frame 0 (always
    visible). Mirrors the inline check in the multi-object worker.
    """
    return frame_idx >= object_start_frames.get(obj_id, 0)


def resolve_object_start_frames(objects, video_fps, total_frames):
    """Resolve each object's seed frame, with ``start_frame`` authoritative.

    ``start_frame`` is what the UI displays and what the user drew the box
    on, so it wins whenever present. ``start_time`` is only a fallback for
    older request payloads that predate the field; deriving the seed frame
    from ``start_time * fps`` can diverge from the UI frame due to fps
    rounding. Raises ``ValueError`` when a resolved frame is outside the
    video.
    """
    object_start_frames = {}
    for obj in objects:
        raw_start_frame = obj.get("start_frame")
        if raw_start_frame is None or not isinstance(raw_start_frame, int) or isinstance(raw_start_frame, bool):
            if obj.get("start_time") is not None:
                start_frame = int(round(float(obj["start_time"]) * video_fps))
            else:
                start_frame = 0
        else:
            start_frame = raw_start_frame
        if start_frame < 0 or start_frame >= total_frames:
            raise ValueError(
                f"Object {obj['id']} seed frame {start_frame} is outside the video "
                f"(0-{total_frames - 1})"
            )
        object_start_frames[obj["id"]] = start_frame
        anchors = obj.get("reanchors") or []
        if not isinstance(anchors, list):
            raise ValueError(f"Object {obj['id']} reanchors must be a list")
        for anchor in anchors:
            frame = anchor.get("frame") if isinstance(anchor, dict) else None
            if not isinstance(frame, int) or isinstance(frame, bool):
                raise ValueError(f"Object {obj['id']} reanchor frame must be an integer")
            if frame <= start_frame or frame >= total_frames:
                # A reanchor at the start frame is redundant with the initial
                # box (both would prompt the same object at the same frame);
                # earlier frames are outside the object's visible range.
                raise ValueError(
                    f"Object {obj['id']} reanchor frame {frame} must be strictly "
                    f"after its start frame {start_frame} and inside the video "
                    f"({start_frame + 1}-{total_frames - 1})"
                )
    return object_start_frames


def object_prompts_for_chunk(
    objects,
    object_start_frames,
    current_boxes,
    chunk_start,
    chunk_end,
):
    """Return each object's prompt boxes that belong in the current video chunk.

    Previously-started objects resume at the chunk boundary with their latest
    tracked box. Explicit reanchors in the chunk are additional prompts for
    that same object, not new object IDs.
    """
    prompts = []
    for obj in objects:
        object_id = obj["id"]
        start_frame = object_start_frames[object_id]
        if start_frame >= chunk_end:
            continue
        if start_frame >= chunk_start:
            prompts.append((object_id, start_frame - chunk_start, obj["box"]))
        else:
            prompts.append((object_id, 0, current_boxes[object_id]))

        for anchor in obj.get("reanchors") or []:
            frame = anchor["frame"]
            if chunk_start <= frame < chunk_end:
                prompts.append((object_id, frame - chunk_start, anchor["box"]))

    return sorted(prompts, key=lambda prompt: (prompt[1], prompt[0]))


# Index of the optional ``output_dir`` argument in the re-anchor worker's argv
# (``argv[13]`` is the optional model id that follows it).
REANCHOR_OUTPUT_DIR_ARG = 12


def resolve_reanchor_output_dir(argv: list[str], frames_dir: str) -> Path:
    """Where the re-anchor worker reads and writes the dataset.

    The service passes the staged dataset dir as ``argv[12]`` (optionally
    followed by a model id at ``argv[13]``). The dir is used whenever it is
    present — i.e. for BOTH 13- and 14-element argv — otherwise a scratch
    ``dataset`` dir under the frames dir. A strict ``== 13`` check silently
    discarded the real dataset dir whenever a model id was also passed, so
    re-anchors changed nothing.
    """
    if len(argv) > REANCHOR_OUTPUT_DIR_ARG:
        return Path(argv[REANCHOR_OUTPUT_DIR_ARG])
    return Path(frames_dir) / "dataset"
