import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import cv2  # Added OpenCV import for video processing
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

from cvf_core.worker.envconfig import env_int, env_str
from tracking_worker.common import (
    MODEL_CONFIGS,
    PREVIEW_JPEG_QUALITY,
    SAM2_ROOT,
    bbox_to_yolo,
    canonicalize_class_names,
    configure_cuda_math,
    format_yolo_line,
    load_classes,
    mask_to_bbox,
    object_prompts_for_chunk,
    object_visible_at_frame,
    prepare_checkpoint,
    resolve_object_start_frames,
    sam2_autocast,
)
from tracking_worker.gpu_tuning import WriterPool, boundary_prompt_mode, chunk_frames, offload_state


def create_annotations_xml(
    output_dir, frame_files, frame_sizes, frame_annotations, class_names
):
    xml_path = os.path.join(output_dir, "annotations.xml")
    root = ET.Element("annotations")

    # Fix the XML element creation (was malformed)
    version_element = ET.SubElement(root, "version")
    version_element.text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")

    name_element = ET.SubElement(task, "name")
    name_element.text = os.path.basename(os.path.dirname(output_dir))

    labels = ET.SubElement(task, "labels")

    label_names_by_id = canonicalize_class_names(class_names)
    for label_name in dict.fromkeys(label_names_by_id.values()):
        label = ET.SubElement(labels, "label")

        name_element = ET.SubElement(label, "name")
        name_element.text = label_name

        color_element = ET.SubElement(label, "color")
        color_element.text = "#ff0000"

        type_element = ET.SubElement(label, "type")
        type_element.text = "rectangle"

        ET.SubElement(label, "attributes")

    for frame_idx, filename in enumerate(frame_files):
        width, height = frame_sizes[frame_idx]
        image = ET.SubElement(
            root,
            "image",
            {
                "id": str(frame_idx),
                "name": filename,
                "width": str(width),
                "height": str(height),
            },
        )

        annotations = frame_annotations.get(frame_idx, [])

        for annotation in annotations:
            class_id = annotation["class_id"]
            bbox = annotation["bbox"]
            xtl, ytl, xbr, ybr = bbox
            label_name = label_names_by_id.get(class_id, f"class_{class_id}")
            ET.SubElement(
                image,
                "box",
                {
                    "label": label_name,
                    "source": "auto",
                    "occluded": "0",
                    "xtl": f"{xtl:.2f}",
                    "ytl": f"{ytl:.2f}",
                    "xbr": f"{xbr:.2f}",
                    "ybr": f"{ybr:.2f}",
                    "z_order": "0",
                },
            )

    # Write XML
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return xml_path


def write_frame_outputs(preview_dir, labels_dir, mask_dir, frame_idx, overlay, yolo_lines, masks, quality):
    """Write one frame's mask PNGs, label file and preview. Runs on a writer thread."""
    for obj_id, mask in masks:
        Image.fromarray(mask * 255).save(os.path.join(mask_dir, f"{frame_idx:06d}_obj{obj_id}.png"))
    with open(os.path.join(labels_dir, f"{frame_idx:06d}.txt"), "w") as f:
        f.write("\n".join(yolo_lines))
    Image.fromarray(overlay).save(os.path.join(preview_dir, f"{frame_idx:06d}.jpg"), quality=quality)


def write_empty_frame(
    frame_idx, frame_array, preview_dir, labels_dir, frame_sizes, frame_annotations, quality=PREVIEW_JPEG_QUALITY
):
    """Write a preview + empty label row for a frame with no tracked objects.

    ``frame_array`` is the already-decoded BGR frame, so no disk re-read.
    """
    frame_array = cv2.cvtColor(frame_array, cv2.COLOR_BGR2RGB)
    frame_sizes[frame_idx] = (frame_array.shape[1], frame_array.shape[0])
    frame_annotations[frame_idx] = []
    Image.fromarray(frame_array).save(
        os.path.join(preview_dir, f"{frame_idx:06d}.jpg"), quality=quality
    )
    with open(os.path.join(labels_dir, f"{frame_idx:06d}.txt"), "w"):
        pass

def main():

    # argv layout: [script, video, objects, classes, (output_dir), (model_id)]
    # So valid total lengths are 4 (no optionals), 5 (output_dir) or 6 (both).
    if len(sys.argv) not in (4, 5, 6):
        print("Usage:")
        print(
            "python multi_object_worker.py "
            "<video_file> "
            "<objects_json> "
            "<classes_json> "
            "[output_dir] "
            "[model_id]"
        )
        sys.exit(1)

    video_path = sys.argv[1]
    objects_json = sys.argv[2]
    classes_json = sys.argv[3]
    # output_dir is present whenever a 4th argument was supplied, regardless of
    # whether model_id (the 5th argument) is also present.
    requested_output_dir = sys.argv[4] if len(sys.argv) >= 5 else None
    model_id = sys.argv[5] if len(sys.argv) >= 6 else "base_plus"
    
    # Load the appropriate config directly based on model ID, without setting environment variables
    with open(objects_json, "r") as f:
        objects = json.load(f)

    if not objects:
        print("No objects supplied.")
        sys.exit(1)

    class_names = load_classes(classes_json)

    print(f"Objects: {len(objects)}")

    # Video processing - replaced frame directory logic
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(video_fps) or video_fps <= 0:
        raise ValueError(f"Invalid video frame rate: {video_fps}")

    # start_frame is authoritative (it is what the UI displays and what the
    # user drew the box on); start_time is only a fallback for older payloads.
    object_start_frames = resolve_object_start_frames(objects, video_fps, total_frames)

    print(f"Video: {total_frames} frames, {width}x{height} at {video_fps:g} FPS")

    # Create synthetic frame files list for consistency with existing code
    frame_files = [f"frame_{i:06d}.jpg" for i in range(total_frames)]

    if not frame_files:
        print("No image frames found.")
        sys.exit(1)

    print(f"Found {len(frame_files)} frames.")

    # Output
    output_dir = requested_output_dir or os.path.join(os.path.dirname(video_path), "dataset")
    mask_dir = os.path.join(output_dir, "masks")
    preview_dir = os.path.join(output_dir, "previews")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    # Persist the intended per-object visibility range so downstream tools
    # (e.g. the quality check) can validate the dataset without needing any
    # in-memory job state that does not survive an API restart. Field names
    # mirror ObjectTrack.to_dict() so the file is directly consumable.
    objects_meta = [
        {
            "object_id": obj["id"],
            "class_id": obj["class_id"],
            "class_name": class_names.get(obj["class_id"], f"class_{obj['class_id']}"),
            "start_frame": object_start_frames[obj["id"]],
            "end_frame": total_frames - 1,
            # Prompt provenance: frames that received an extra SAM 2 box
            # (reanchors) are the ones most likely to need human review.
            # Additive key — consumers that ignore unknown fields are unaffected.
            "reanchors": [
                {"frame": anchor["frame"], "bbox": list(anchor["box"])}
                for anchor in obj.get("reanchors") or []
            ],
        }
        for obj in objects
    ]
    with open(os.path.join(output_dir, "objects.json"), "w") as f:
        json.dump(objects_meta, f, indent=2)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        configure_cuda_math()

    # SAM2
    print("Loading SAM2 video predictor...")
    if os.path.isdir(SAM2_ROOT):  # the container image; a bundle has SAM 2 as an installed package and stays where it is
        os.chdir(SAM2_ROOT)
    
    config_file = MODEL_CONFIGS.get(model_id, MODEL_CONFIGS["base_plus"])
    checkpoint = prepare_checkpoint(config_file)
    predictor = build_sam2_video_predictor(config_file["config"], checkpoint, device=device)
    print("SAM2 video predictor loaded.")

    # Annotation storage
    frame_sizes = {}
    frame_annotations = {}
    current_boxes = {
        obj["id"]: [float(value) for value in obj["box"]] for obj in objects
    }
    total_vram = torch.cuda.get_device_properties(0).total_memory if device == "cuda" else None
    chunk_size = chunk_frames(
        env_int("SAM2_TRACKING_CHUNK_SIZE", 0, minimum=0) or None,
        total_vram,
        width * height * 3,
        env_int("SAM2_CHUNK_RAM_MB", 4096, minimum=64) * 1024 * 1024,
    )
    boundary_mode = boundary_prompt_mode(env_str("SAM2_BOUNDARY_PROMPT", "mask"))
    lost_after = env_int("SAM2_LOST_AFTER_FRAMES", 30, minimum=1)
    # What each object looked like when last seen, for carrying it into the next chunk.
    last_masks: dict[int, np.ndarray] = {}
    empty_run: dict[int, int] = {}
    lost: set[int] = set()
    print(f"Chunk size: {chunk_size} frames, boundary prompt: {boundary_mode}")
    # The mask-memory bank is stored per object per frame (~10MB each at
    # 1024x1024). Keeping it on the GPU for every object in a chunk is what
    # makes multi-object runs exhaust VRAM (5 objects x 360 frames ~ 18GB);
    # CPU state offload costs only a few fps and makes VRAM usage flat with
    # object count. Video frames stay offloaded too; async loading overlaps
    # frame decode with inference on CUDA.
    # Video frames stay offloaded; the memory bank is offloaded unless it fits in VRAM
    # (SAM2_OFFLOAD_STATE_TO_CPU=auto|true|false).
    offload_video_to_cpu = True
    free_vram = torch.cuda.mem_get_info()[0] if device == "cuda" else None
    offload_state_to_cpu = offload_state(
        env_str("SAM2_OFFLOAD_STATE_TO_CPU", "auto"), free_vram, len(objects), chunk_size
    )
    preview_quality = env_int("SAM2_PREVIEW_JPEG_QUALITY", PREVIEW_JPEG_QUALITY, minimum=1)
    writers = WriterPool(
        threads=env_int("SAM2_WRITER_THREADS", 4, minimum=1),
        max_pending=env_int("SAM2_WRITER_QUEUE", 64, minimum=1),
    )
    async_loading_frames = device == "cuda"
    print(
        "SAM2 memory mode: "
        f"video_cpu={offload_video_to_cpu}, "
        f"state_cpu={offload_state_to_cpu}, "
        f"async_frames={async_loading_frames}"
    )

    # Track
    print(f"Starting tracking in chunks of {chunk_size} frames...")
    processed_frames = 0
    while True:
        chunk_start = processed_frames
        with tempfile.TemporaryDirectory(prefix="sam2-frames-") as chunk_dir:
            # BGR frames decoded once per chunk: written as JPEGs for SAM 2
            # and reused directly for previews/empty frames, so the video is
            # never decoded (or re-read from disk) a second time.
            chunk_arrays: list[np.ndarray] = []
            while len(chunk_arrays) < chunk_size:
                success, frame_array = cap.read()
                if not success:
                    break
                chunk_path = os.path.join(chunk_dir, f"{len(chunk_arrays):06d}.jpg")
                if not cv2.imwrite(chunk_path, frame_array):
                    raise RuntimeError(f"Could not write temporary frame {chunk_path}")
                chunk_arrays.append(frame_array)
            chunk_frame_count = len(chunk_arrays)

            if chunk_frame_count == 0:
                break

            print(
                f"Initializing video chunk {chunk_start}-{chunk_start + chunk_frame_count - 1}..."
            )
            chunk_end = chunk_start + chunk_frame_count
            active_objects = [
                obj for obj in objects
                if object_start_frames[obj["id"]] < chunk_end
            ]
            if not active_objects:
                for local_frame_idx in range(chunk_frame_count):
                    write_empty_frame(
                        chunk_start + local_frame_idx,
                        chunk_arrays[local_frame_idx],
                        preview_dir,
                        labels_dir,
                        frame_sizes,
                        frame_annotations,
                        preview_quality,
                    )
                processed_frames += chunk_frame_count
                print(f"Completed {processed_frames}/{total_frames} frames.")
                continue

            chunk_prompts = object_prompts_for_chunk(
                active_objects,
                object_start_frames,
                current_boxes,
                chunk_start,
                chunk_end,
            )
            # An object that disappeared for good is not re-prompted from a stale box.
            chunk_prompts = [
                p for p in chunk_prompts
                if not (p[0] in lost and object_start_frames[p[0]] < chunk_start and p[1] == 0)
            ]
            if not chunk_prompts:
                for local_frame_idx in range(chunk_frame_count):
                    write_empty_frame(
                        chunk_start + local_frame_idx, chunk_arrays[local_frame_idx], preview_dir,
                        labels_dir, frame_sizes, frame_annotations, preview_quality,
                    )
                processed_frames += chunk_frame_count
                print(f"Completed {processed_frames}/{total_frames} frames.")
                continue
            first_prompt_frame = min(frame_idx for _, frame_idx, _ in chunk_prompts)
            for local_frame_idx in range(first_prompt_frame):
                write_empty_frame(
                    chunk_start + local_frame_idx,
                    chunk_arrays[local_frame_idx],
                    preview_dir,
                    labels_dir,
                    frame_sizes,
                    frame_annotations,
                    preview_quality,
                )

            # Run SAM 2 inference under bfloat16 autocast on CUDA (upstream
            # SAM 2 inference path) so the bfloat16 mask-memory features and
            # the float32 weights agree inside F.linear. Plain float32 on CPU.
            with sam2_autocast(device):
                inference_state = predictor.init_state(
                    video_path=chunk_dir,
                    offload_video_to_cpu=offload_video_to_cpu,
                    offload_state_to_cpu=offload_state_to_cpu,
                    async_loading_frames=async_loading_frames,
                )

                for object_id, frame_idx, bbox in chunk_prompts:
                    resumed = object_start_frames[object_id] < chunk_start and frame_idx == 0
                    if resumed and boundary_mode == "mask" and object_id in last_masks:
                        # Carry the object over with its mask: more faithful than a box.
                        predictor.add_new_mask(
                            inference_state=inference_state,
                            frame_idx=frame_idx,
                            obj_id=object_id,
                            mask=last_masks[object_id],
                        )
                        continue
                    predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=frame_idx,
                        obj_id=object_id,
                        box=np.array(bbox, dtype=np.float32),
                    )

                print(f"Video chunk {chunk_start}-{chunk_start + chunk_frame_count - 1} initialized.")
                for local_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                    inference_state,
                    start_frame_idx=first_prompt_frame,
                ):
                    frame_idx = chunk_start + local_frame_idx
                    if local_frame_idx >= len(chunk_arrays):
                        print(f"Warning: no decoded frame for index {frame_idx}")
                        continue
                    frame_array = chunk_arrays[local_frame_idx]
                    frame_array = cv2.cvtColor(frame_array, cv2.COLOR_BGR2RGB)
                    image_height, image_width = frame_array.shape[:2]
                    frame_sizes[frame_idx] = (image_width, image_height)

                    # Per-frame storage
                    yolo_lines = []
                    frame_annotations[frame_idx] = []
                    overlay = frame_array.copy()
                    frame_masks = []
                    for object_index, obj_id in enumerate(out_obj_ids):

                        obj = next((candidate for candidate in active_objects if candidate["id"] == obj_id), None)
                        if obj is None:
                            continue
                        if not object_visible_at_frame(frame_idx, object_start_frames, obj_id):
                            continue

                        mask = out_mask_logits[object_index] > 0
                        mask = mask.squeeze().detach().cpu().numpy().astype(np.uint8)
                        frame_masks.append((obj_id, mask))

                        bbox = mask_to_bbox(mask)
                        if bbox is None:
                            print(f"Frame {frame_idx}: object {obj_id} empty")
                            empty_run[obj_id] = empty_run.get(obj_id, 0) + 1
                            if empty_run[obj_id] > lost_after and obj_id not in lost:
                                lost.add(obj_id)
                                print(f"Frame {frame_idx}: object {obj_id} lost")
                            continue

                        empty_run[obj_id] = 0
                        lost.discard(obj_id)
                        last_masks[obj_id] = mask.astype(bool)
                        current_boxes[obj_id] = [float(value) for value in bbox]
                        class_id = obj["class_id"]
                        yolo = bbox_to_yolo(bbox, image_width, image_height)
                        yolo_lines.append(format_yolo_line(class_id, yolo))
                        frame_annotations[frame_idx].append(
                            {"object_id": obj_id, "class_id": class_id, "bbox": bbox}
                        )
                        overlay[mask == 1] = (
                            overlay[mask == 1] * 0.5 + np.array([255, 0, 0]) * 0.5
                        ).astype(np.uint8)

                    # The GPU loop only queues the writes; encoding happens on writer threads.
                    writers.submit(
                        write_frame_outputs, preview_dir, labels_dir, mask_dir, frame_idx,
                        overlay, yolo_lines, frame_masks, preview_quality,
                    )
                    print(f"Frame {frame_idx}: {len(yolo_lines)} objects")

            # With state offloaded to CPU the GPU cache is small and stable;
            # calling empty_cache() here would only force re-allocation and a
            # device sync between chunks.
            del inference_state
            writers.drain()
            processed_frames += chunk_frame_count
            print(f"Completed {processed_frames}/{total_frames} frames.")

    cap.release()
    writers.close()
    if processed_frames != total_frames:
        print(
            f"Warning: the video reported {total_frames} frames but {processed_frames} were decoded; "
            "using the decoded count."
        )
        frame_files = [f"frame_{i:06d}.jpg" for i in range(processed_frames)]

    # Annotations XML (CVAT 1.1 image-task format — a standard, plain artifact)
    print()
    print("Generating annotations...")

    annotations_path = create_annotations_xml(
        output_dir=output_dir,
        frame_files=frame_files,
        frame_sizes=frame_sizes,
        frame_annotations=frame_annotations,
        class_names=class_names,
    )

    # Summary
    total_annotations = sum(len(items) for items in frame_annotations.values())

    print()
    print("Tracking + YOLO + annotations generation complete.")
    print(f"Dataset: {output_dir}")
    print(f"YOLO labels: {labels_dir}")
    print(f"Annotations: {annotations_path}")
    print(f"Total annotations: " f"{total_annotations}")

if __name__ == "__main__":
    main()
