"""Repeatable tracking / re-anchor benchmark (plan 06 section 5, step 1).

Needs a running stack: the API, Azurite (or Azure), Redis, and a tracking worker
on the GPU you want to measure (``jobs-tracking,jobs-reanchor``), plus a media
worker if you want the automatic quality check to finish. See ``README.md``.

    python benchmarks/run_benchmark.py --frames 1000 --objects 3 --width 1920 --height 1080

It draws a synthetic clip, tracks it, optionally re-anchors an object late in the
video, and prints one JSON line with the wall times, the output counts and the API
event-loop lag observed meanwhile. Run it on the code before and after a change and
compare the lines; keep the results under ``plan/benchmarks/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--objects", type=int, default=3)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--model", default="tiny", help="tracking model id from the catalog")
    parser.add_argument("--reanchor-start", type=int, default=-1,
                        help="re-anchor object 1 from this frame (negative = skip)")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    import cv2
    import numpy as np

    from foundry_api.blob import keys
    from foundry_api.config import load_settings
    from foundry_api.config.container import build_container

    def call(method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            args.api + path, data=data, method=method, headers={"content-type": "application/json", **(headers or {})}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
            return (json.loads(raw) if raw else None), {k.lower(): v for k, v in response.headers.items()}

    settings = load_settings()
    blob = build_container(settings).blob_client
    blob.ensure_containers([settings.blob.video_container, settings.blob.dataset_container])

    job, _ = call("POST", "/api/v1/jobs", {"classes": [{"name": f"c{i}"} for i in range(args.objects)]})
    job_id = job["jobId"]

    clip = Path(tempfile.mkdtemp(prefix="cvf-bench-")) / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    scale = args.width / 1280
    boxes = [tuple(int(v * scale) for v in (40 + 150 * k, 60 + 90 * k, 140 + 150 * k, 160 + 90 * k)) for k in range(args.objects)]
    drift = max(1, int(200 * scale))
    for i in range(args.frames):
        frame = np.full((args.height, args.width, 3), 190, dtype=np.uint8)
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            dx = (i * 2) % drift
            cv2.rectangle(frame, (x1 + dx, y1), (x2 + dx, y2), (30 + 70 * (k % 3), 60, 220 - 60 * (k % 3)), -1)
        writer.write(frame)
    writer.release()
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, keys.video_key(job_id, "clip.mp4"))
    call("PUT", f"/tracking/jobs/{job_id}", {"video_file": "clip.mp4", "draft": True})

    _, headers = call("GET", f"/api/v1/jobs/{job_id}/annotations")
    objects = [
        {"objectId": k + 1, "classId": k, "className": f"c{k}", "startFrame": 0,
         "initialBbox": {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}}
        for k, b in enumerate(boxes)
    ]
    call("PUT", f"/api/v1/jobs/{job_id}/annotations", {"objects": objects}, {"If-Match": headers["etag"]})

    def wait(path, key="state"):
        started = time.time()
        last = {}
        while time.time() - started < args.timeout:
            last, _ = call("GET", path)
            if str(last.get(key)).upper() in ("COMPLETED", "FAILED", "CANCELLED"):
                break
            time.sleep(2)
        return last, time.time() - started

    run, _ = call("POST", f"/api/v1/jobs/{job_id}/tracking-runs", {"modelId": args.model},
                  {"Idempotency-Key": f"bench-{time.time()}"})
    tracking, tracking_seconds = wait(f"/api/v1/jobs/{job_id}/tracking-runs/{run['runId']}")
    names = [b["name"] for b in blob.list_blobs(settings.blob.dataset_container, keys.dataset_prefix(job_id))]
    result = {
        "frames": args.frames, "objects": args.objects, "size": f"{args.width}x{args.height}", "model": args.model,
        "trackingState": tracking.get("state"), "trackingSeconds": round(tracking_seconds, 1),
        "masks": sum("/masks/" in n for n in names), "labels": sum("/labels/" in n for n in names),
        "previews": sum("/previews/" in n for n in names),
    }

    if args.reanchor_start >= 0 and tracking.get("state") == "COMPLETED":
        x1, y1, x2, y2 = boxes[0]
        dx = (args.reanchor_start * 2) % drift
        started = time.time()
        op, _ = call("POST", f"/api/v1/jobs/{job_id}/reanchors", {"items": [{
            "objectId": 1, "startFrame": args.reanchor_start,
            "bbox": {"x1": x1 + dx, "y1": y1, "x2": x2 + dx, "y2": y2}}]})
        status, seconds = wait(f"/api/v1/jobs/{job_id}/reanchors/{op['operationId']}", key="status")
        result.update(reanchorStart=args.reanchor_start, reanchorState=status.get("status"),
                      reanchorSeconds=round(seconds, 1))

    try:
        ready, _ = call("GET", "/health/ready")
        result["eventLoopLag"] = ready.get("eventLoopLag")
    except Exception:  # noqa: BLE001 - the lag is a bonus reading
        pass
    print(json.dumps(result))
    return 0 if result["trackingState"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
