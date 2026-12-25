import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor  # type: ignore

from cvf_core.domain.mask_io import read_mask
from cvf_core.worker.envconfig import env_int
from tracking_worker.common import (
    SAM2_ROOT,
    bbox_to_yolo,
    get_frames,
    load_classes,
    mask_to_bbox,
    prepare_checkpoint,
    resolve_model_config,
    resolve_reanchor_output_dir,
    sam2_autocast,
)


# Load object manifest
def load_objects(objects_json):

    with open(
        objects_json,
        "r",
        encoding="utf-8",
    ) as f:

        objects = json.load(f)

    object_classes = {}

    for obj in objects:

        object_id = int(obj["id"])

        class_id = int(obj["class_id"])

        object_classes[object_id] = class_id

    return object_classes


# Rebuild ONE frame's YOLO labels from ALL masks
# This is important.
# We don't want to destroy other objects when re-anchoring
# one object.
def rebuild_frame_labels(
    frame_idx,
    frame_path,
    mask_dir,
    labels_dir,
    object_classes,
):

    with Image.open(frame_path) as image:

        width, height = image.size

    yolo_lines = []

    # Find every object mask for this frame
    pattern = f"{frame_idx:06d}_obj*.png"
    mask_paths = sorted(mask_dir.glob(pattern))

    for mask_path in mask_paths:
        filename = mask_path.name

        # Example:
        #
        # 000060_obj1.png
        #
        # Extract object ID.

        try:
            obj_id_text = filename.split("_obj", 1)[1].split(".", 1)[0]
            obj_id = int(obj_id_text)

        except Exception:
            continue

        if obj_id not in object_classes:
            continue

        class_id = object_classes[obj_id]
        # Bounded read: a mask that is too large, not a PNG, not 1-bit/grey/palette or not the frame's size is skipped.
        mask = read_mask(mask_path, width, height)
        if mask is None:
            continue
        mask = mask > 0
        bbox = mask_to_bbox(mask)
        if bbox is None:

            continue

        cx, cy, bw, bh = bbox_to_yolo(
            bbox,
            width,
            height,
        )

        yolo_lines.append(
            f"{class_id} " f"{cx:.6f} " f"{cy:.6f} " f"{bw:.6f} " f"{bh:.6f}"
        )

    # Write labels
    label_path = labels_dir / f"{frame_idx:06d}.txt"

    with open(
        label_path,
        "w",
        encoding="utf-8",
    ) as f:
        if yolo_lines:
            f.write("\n".join(yolo_lines))
            f.write("\n")


def main():

    # argv:
    #
    # 0 script
    # 1 frames_dir
    # 2 objects_json
    # 3 classes_json
    # 4 target_obj_id
    # 5 target_class_id
    # 6 start_frame
    # 7 end_frame
    # 8 x1
    # 9 y1
    # 10 x2
    # 11 y2
    # 12 [output_dir]
    # 13 [model_id]

    if len(sys.argv) not in (12, 13, 14):

        print(
            "Usage:\n"
            "python reanchor_worker.py "
            "<frames_dir> "
            "<objects_json> "
            "<classes_json> "
            "<target_obj_id> "
            "<target_class_id> "
            "<start_frame> "
            "<end_frame> "
            "<x1> <y1> <x2> <y2> "
            "[output_dir] "
            "[model_id]"
        )

        sys.exit(1)

    frames_dir = sys.argv[1]
    objects_json = sys.argv[2]
    classes_json = sys.argv[3]
    target_obj_id = int(sys.argv[4])
    target_class_id = int(sys.argv[5])
    start_frame = int(sys.argv[6])
    end_frame = int(sys.argv[7])
    x1 = int(sys.argv[8])
    y1 = int(sys.argv[9])
    x2 = int(sys.argv[10])
    y2 = int(sys.argv[11])
    model_id = sys.argv[13] if len(sys.argv) >= 14 else "base_plus"

    # The extracted frames may start part-way into the video: ``frame_offset`` is the
    # video frame that file 000000 holds. Frame numbers on the command line and in
    # output file names are video frames; the predictor works on file indexes.
    frame_offset = env_int("REANCHOR_FRAME_OFFSET", 0, minimum=0)
    video_start, video_end = start_frame, end_frame
    start_frame -= frame_offset
    end_frame -= frame_offset

    # Validate
    if end_frame < start_frame:
        print("End frame must be >= start frame.")
        sys.exit(1)

    if os.path.isdir(SAM2_ROOT):  # the container image; a bundle has SAM 2 as an installed package and stays where it is
        os.chdir(SAM2_ROOT)

    frames = get_frames(frames_dir)

    if not frames:
        print("No image frames found.")
        sys.exit(1)

    if start_frame < 0:
        print("Invalid start frame.")
        sys.exit(1)

    if start_frame >= len(frames):
        print(f"Invalid start frame: {start_frame}")
        sys.exit(1)

    if end_frame == -1:
        end_frame = len(frames) - 1
    if end_frame >= len(frames):
        print(f"Invalid end frame: {end_frame}")
        sys.exit(1)

    print(f"Found {len(frames)} frames.")
    print(f"Object: {target_obj_id}")
    class_names = load_classes(classes_json)
    print(
        f"Class: {target_class_id} " f"({class_names.get(target_class_id, 'unknown')})"
    )

    print(f"Range: {video_start} -> {video_end}")
    print(f"New box: " f"({x1}, {y1}) -> ({x2}, {y2})")

    # Objects
    object_classes = load_objects(objects_json)

    if target_obj_id not in object_classes:

        print(f"Object {target_obj_id} " "not found in objects JSON.")

        sys.exit(1)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    if device == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    # Load SAM2 — the same model that produced the original track.
    print("Loading SAM2 video predictor...")

    model_config = resolve_model_config(model_id)
    print(f"Re-anchor model: {model_id or 'base_plus'}")
    predictor = build_sam2_video_predictor(
        model_config["config"],
        prepare_checkpoint(model_config),
        device=device,
    )

    print("SAM2 video predictor loaded.")

    # Initialize video
    print("Initializing video...")
    # Run SAM 2 inference under bfloat16 autocast on CUDA (upstream
    # SAM 2 inference path) so the bfloat16 mask-memory features and
    # the float32 weights agree inside F.linear. Plain float32 on CPU.
    # State offload keeps the per-frame mask-memory bank in CPU RAM so a
    # long re-anchor range cannot exhaust VRAM (same rationale as the
    # multi-object worker).
    with sam2_autocast(device):
        inference_state = predictor.init_state(
            video_path=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=device == "cuda",
        )
    print("Video initialized.")

    # New anchor
    box = np.array(
        [
            x1,
            y1,
            x2,
            y2,
        ],
        dtype=np.float32,
    )

    with sam2_autocast(device):
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=start_frame,
            obj_id=target_obj_id,
            box=box,
        )

    print("New anchor added.")

    # Output directories
    output_dir = resolve_reanchor_output_dir(sys.argv, frames_dir)
    mask_dir = output_dir / "masks"
    labels_dir = output_dir / "labels"
    exclusions_path = output_dir / "review" / "exclusions.json"
    exclusions = {}
    if exclusions_path.is_file():
        with open(exclusions_path, "r", encoding="utf-8") as f:
            exclusions = json.load(f)
    ignored_frames = {
        int(frame) for frame in exclusions.get("ignoredFrames", [])
        if str(frame).isdigit()
    }
    not_visible = {
        int(frame): {int(object_id) for object_id in object_ids}
        for frame, object_ids in (exclusions.get("notVisible") or {}).items()
        if str(frame).isdigit() and isinstance(object_ids, list)
    }

    mask_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Propagate ONLY through requested range
    print()
    print("Re-tracking corrected range...")
    print(f"Frames {video_start} -> {video_end}")
    processed = 0

    with sam2_autocast(device):
        for (
            frame_idx,
            out_obj_ids,
            out_mask_logits,
        ) in predictor.propagate_in_video(
            inference_state,
            start_frame_idx=start_frame,
            max_frame_num_to_track=end_frame - start_frame,
            reverse=False,
        ):
            local_idx = frame_idx
            frame_idx = local_idx + frame_offset

            # HARD STOP
            # SAM2 may continue yielding frames after end_frame.
            # Do NOT touch them.
            if local_idx > end_frame:
                print(f"Reached end frame {video_end}. " "Stopping.")
                break

            if frame_idx in ignored_frames or target_obj_id in not_visible.get(frame_idx, set()):
                continue

            # Find target object
            object_index = None

            for i, obj_id in enumerate(out_obj_ids):
                if int(obj_id) == target_obj_id:
                    object_index = i
                    break

            if object_index is None:
                print(f"Frame {frame_idx}: " "target object not returned.")
                continue

            # Mask
            mask = out_mask_logits[object_index] > 0
            mask = mask.squeeze()
            mask = mask.detach().cpu().numpy().astype(np.uint8)

            # Save target mask
            # Only this object's mask is replaced.
            mask_path = mask_dir / f"{frame_idx:06d}_" f"obj{target_obj_id}.png"
            Image.fromarray(mask * 255).save(mask_path)

            # Rebuild YOLO labels from ALL masks
            # This preserves other objects.
            rebuild_frame_labels(
                frame_idx=frame_idx,
                frame_path=frames[local_idx],
                mask_dir=mask_dir,
                labels_dir=labels_dir,
                object_classes=object_classes,
            )

            print(f"Frame {frame_idx}: " f"object {target_obj_id} " "mask + labels updated")

            processed += 1

    # Summary
    print()
    print("=" * 60)
    print("RE-ANCHOR COMPLETE")
    print("=" * 60)
    print(f"Object: {target_obj_id}")
    print(f"Range: {video_start} -> {video_end}")
    print(f"Frames updated: {processed}")
    print("Frames outside the requested range " "were not modified.")


if __name__ == "__main__":
    main()
