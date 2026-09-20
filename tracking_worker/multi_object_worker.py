import os
import sys
import json
import xml.etree.ElementTree as ET
import cv2  # Added OpenCV import for video processing

import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor

from common import (
    CHECKPOINT,
    MODEL_CONFIG,
    SAM2_ROOT,
    get_frames,
    load_classes,
    mask_to_bbox,
    bbox_to_yolo,
)

def create_cvat_xml(
    output_dir, frame_files, frame_sizes, frame_annotations, class_names
):
    xml_path = os.path.join(output_dir, "annotations.xml")
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = os.path.basename(os.path.dirname(output_dir))
    labels = ET.SubElement(task, "labels")

    for class_id in sorted(class_names):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = class_names[class_id]
        ET.SubElement(label, "color").text = "#ff0000"
        ET.SubElement(label, "type").text = "rectangle"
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
            label_name = class_names.get(class_id, f"class_{class_id}")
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

def main():

    if len(sys.argv) != 4:
        print("Usage:")
        print(
            "python multi_object_worker.py "
            "<video_file> "
            "<objects_json> "
            "<classes_json>"
        )
        sys.exit(1)

    video_path = sys.argv[1]
    objects_json = sys.argv[2]
    classes_json = sys.argv[3]

    # Load objects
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

    print(f"Video: {total_frames} frames, {width}x{height}")

    # Create synthetic frame files list for consistency with existing code
    frame_files = [f"frame_{i:06d}.jpg" for i in range(total_frames)]

    if not frame_files:
        print("No image frames found.")
        sys.exit(1)

    print(f"Found {len(frame_files)} frames.")

    # Output
    output_dir = os.path.join(os.path.dirname(video_path), "dataset")
    mask_dir = os.path.join(output_dir, "masks")
    preview_dir = os.path.join(output_dir, "previews")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # SAM2
    print("Loading SAM2 video predictor...")
    os.chdir(SAM2_ROOT)
    predictor = build_sam2_video_predictor(MODEL_CONFIG, CHECKPOINT, device=device)
    print("SAM2 video predictor loaded.")

    # Initialize
    print("Initializing video...")
    inference_state = predictor.init_state(video_path=video_path)
    print("Video initialized.")

    # Add objects
    print("Adding objects...")

    for obj in objects:
        box = np.array(obj["box"], dtype=np.float32)
        predictor.add_new_points_or_box(
            inference_state=inference_state, frame_idx=0, obj_id=obj["id"], box=box
        )
        print(f"Added object {obj['id']}")

    # Annotation storage
    frame_sizes = {}
    frame_annotations = {}

    # Track
    print("Starting tracking...")
    for frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
        inference_state
    ):

        # Read from video instead of loading image file
        success, frame_array = cap.read()
        if not success:
            print(f"Warning: Could not read frame {frame_idx}")
            continue

        # Convert BGR to RGB for PIL processing
        frame_array = cv2.cvtColor(frame_array, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(frame_array)
        image_width, image_height = frame.size
        frame_sizes[frame_idx] = (image_width, image_height)

        # Per-frame storage
        yolo_lines = []
        frame_annotations[frame_idx] = []
        overlay = frame_array.copy()
        # Objects
        for object_index, obj_id in enumerate(out_obj_ids):

            obj = None

            for candidate in objects:
                if candidate["id"] == obj_id:
                    obj = candidate
                    break

            if obj is None:
                continue

            # Mask
            mask = out_mask_logits[object_index] > 0
            mask = mask.squeeze()
            mask = mask.detach().cpu().numpy().astype(np.uint8)

            # Save mask
            mask_path = os.path.join(mask_dir, f"{frame_idx:06d}_" f"obj{obj_id}.png")
            Image.fromarray(mask * 255).save(mask_path)

            # BBox
            bbox = mask_to_bbox(mask)

            if bbox is None:
                print(f"Frame {frame_idx}: " f"object {obj_id} empty")
                continue

            class_id = obj["class_id"]

            # YOLO
            yolo = bbox_to_yolo(bbox, image_width, image_height)

            yolo_lines.append(
                f"{class_id} "
                f"{yolo[0]:.6f} "
                f"{yolo[1]:.6f} "
                f"{yolo[2]:.6f} "
                f"{yolo[3]:.6f}"
            )

            # CVAT
            frame_annotations[frame_idx].append(
                {"object_id": obj_id, "class_id": class_id, "bbox": bbox}
            )

            # Overlay
            overlay[mask == 1] = (
                overlay[mask == 1] * 0.5 + np.array([255, 0, 0]) * 0.5
            ).astype(np.uint8)

        # YOLO label
        label_path = os.path.join(labels_dir, f"{frame_idx:06d}.txt")

        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

        # Preview
        preview_path = os.path.join(preview_dir, f"{frame_idx:06d}.jpg")
        Image.fromarray(overlay).save(preview_path, quality=95)
        print(f"Frame {frame_idx}: " f"{len(yolo_lines)} objects")

    # CVAT XML
    print()
    print("Generating CVAT annotations...")

    annotations_path = create_cvat_xml(
        output_dir=output_dir,
        frame_files=frame_files,
        frame_sizes=frame_sizes,
        frame_annotations=frame_annotations,
        class_names=class_names,
    )

    # Summary
    total_annotations = sum(len(items) for items in frame_annotations.values())

    print()
    print("Tracking + YOLO + CVAT generation complete.")
    print(f"Dataset: {output_dir}")
    print(f"YOLO labels: {labels_dir}")
    print(f"CVAT annotations: {annotations_path}")
    print(f"Total annotations: " f"{total_annotations}")

if __name__ == "__main__":
    main()

