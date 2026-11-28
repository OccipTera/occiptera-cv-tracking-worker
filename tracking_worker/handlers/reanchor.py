"""Re-anchor handler for the queue runner.

Same work as the legacy poller's ``_run_reanchor_job``: stage the job's dataset
from blob, extract the source frames, run ``reanchor_worker.py`` as a child
process, and publish the corrected dataset back. Everything lives in private
scratch; progress and cancellation go through the :class:`RunContext`.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path

from cvf_core.blob.client import BlobModifiedError
from cvf_core.domain.review_index import update_review_index, write_review_index
from cvf_core.logging.worker_log import WorkerEventMapper
from cvf_core.settings.tunables import get_tunables
from cvf_core.worker import job_io as legacy
from cvf_core.worker.children import child_command
from cvf_core.worker.envconfig import child_env
from cvf_core.worker.events import legacy_sink
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from tracking_worker.handlers.tracking import stop_child_on_cancel


def run_reanchor(ctx: RunContext) -> dict:
    legacy.EVENT_SINK = legacy_sink(ctx.emit, "reanchor")
    try:
        return _run_reanchor(ctx)
    finally:
        legacy.EVENT_SINK = None


def _run_reanchor(ctx: RunContext) -> dict:
    import cv2

    request = dict(ctx.request)
    operation_id = ctx.attempt_id
    dataset_job_id = str(request["dataset_job_id"])
    tenant_id = request.get("tenant_id")

    with tempfile.TemporaryDirectory(prefix=f"sam2-reanchor-{operation_id}-") as scratch:
        scratch_dir = Path(scratch)
        log_file = scratch_dir / "worker.log.jsonl"
        dataset_dir = scratch_dir / "dataset"
        dataset_dir.mkdir()
        request["output_dir"] = str(dataset_dir)

        legacy._write_job_log(
            log_file, operation_id, "Re-anchor worker starting",
            event="worker_started", nats_event="reanchor.started", tenant_id=tenant_id,
        )
        ctx.report("downloading", 0.0)
        ctx.check_cancel()
        try:
            video_path = legacy._resolve_video_local(request, dataset_job_id, log_file, tenant_id=tenant_id)
        except (ValueError, FileNotFoundError) as exc:
            raise NonRetryable("The source video could not be found.") from exc
        except BlobModifiedError as exc:
            raise NonRetryable("video.modified") from exc

        try:
            from cvf_core.blob import StagingArea, keys
            from cvf_core.settings import load_worker_settings

            settings = load_worker_settings()
            ctx.report("staging", 5.0)
            items = request_items(request)
            first, last = frame_window(items, get_tunables().reanchor_max_span_frames)
            container = request.get("dataset_container") or settings.blob.dataset_container
            blob = legacy._blob_client()
            # With a review index only the masks and labels of the range are needed (and
            # the index is updated for them); without one the whole dataset is staged.
            include = None
            partial = _read_index_frame_count(blob, container, dataset_job_id) is not None
            if partial:
                end = _read_index_frame_count(blob, container, dataset_job_id) - 1
                include = _range_filter(first, end if last is None else min(last, end))
            staged = StagingArea(blob, settings).stage_prefix(
                container, keys.dataset_prefix(dataset_job_id), dataset_dir, include=include,
            )
            if staged == 0:
                raise NonRetryable("No annotated dataset was found for this job.")

            frames_dir = scratch_dir / "frames"
            frames_dir.mkdir()
            ctx.report("extracting", 10.0)
            written = _extract_frames(cv2, video_path, frames_dir, ctx, first, last)
            if written == 0:
                raise NonRetryable("The tracking video has no readable frames in the requested range.")
            # Frames first .. first+written-1 are on disk (named from 000000).
            frame_count = first + written
        finally:
            legacy._remove_cached_video(request, dataset_job_id)

        objects_path = scratch_dir / "objects.json"
        classes_path = scratch_dir / "classes.json"
        objects_path.write_text(json.dumps(request["objects"]), encoding="utf-8")
        classes_path.write_text(json.dumps(request["classes"]), encoding="utf-8")

        # One operation can re-anchor several objects. They run one after another on the
        # same dataset copy: each rewrites its own object's masks and rebuilds the labels
        # from every current mask, so the objects done earlier stay in place.
        for index, item in enumerate(items):
            start = 30.0 + 65.0 * index / len(items)
            _reanchor_one(
                ctx, request, item, index, len(items), frames_dir, objects_path, classes_path,
                dataset_dir, frame_count, log_file, operation_id, tenant_id, start, first,
            )

        ctx.report("publishing", 95.0)
        ctx.check_cancel()
        # The masks changed: refresh what Review reads.
        if partial:
            update_review_index(dataset_dir, first, first + written - 1)
        else:
            write_review_index(dataset_dir)
        legacy._publish_dataset(request, dataset_job_id, log_file, delete_missing=not partial)
        legacy._write_job_log(
            log_file, operation_id, "Re-anchor worker finished",
            event="worker_finished", nats_event="reanchor.completed", tenant_id=tenant_id,
        )
        return {"frames": frame_count}


def _read_index_frame_count(blob, container: str, job_id: str) -> int | None:
    """The frame count in the job's review index, or None when it has none."""
    from cvf_core.blob import keys
    from cvf_core.domain.review_index import INDEX_KEY, VERSION

    try:
        index = json.loads(blob.download_bytes(container, keys.dataset_key(job_id, INDEX_KEY)))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(index, dict) or index.get("version") != VERSION:
        return None
    return int(index.get("frameCount") or 0) or None


SCRIPT_DIR = Path(__file__).resolve().parents[1]  # the one-shot SAM 2 scripts live next to the handlers package
_FRAME_FILE = re.compile(r"^(?:masks|labels)/(\d{6})[_.]")


def _range_filter(first: int, last: int):
    """Which dataset files a re-anchor of frames ``first..last`` needs."""

    def include(relative: str) -> bool:
        if relative == "objects.json" or relative.startswith("review/"):
            return True
        match = _FRAME_FILE.match(relative)
        return match is not None and first <= int(match.group(1)) <= last

    return include


def request_items(request: dict) -> list[dict]:
    """The objects to re-anchor in this operation (older requests carry just one)."""
    items = request.get("items")
    if items:
        return list(items)
    return [{
        "object_id": request["object_id"], "class_id": request["class_id"],
        "start_frame": request["start_frame"], "bbox": request["bbox"],
    }]


def _reanchor_one(ctx, request, item, index, total, frames_dir, objects_path, classes_path, dataset_dir,
                  frame_count, log_file, operation_id, tenant_id, progress_from, frame_offset=0) -> None:
    """Re-anchor one object with the child worker, streaming its output as events."""
    bbox = item["bbox"]
    ctx.report("reanchoring", progress_from)
    process = subprocess.Popen(
        child_command(
            "tracking_worker.reanchor_worker", SCRIPT_DIR / "reanchor_worker.py",
            str(frames_dir), str(objects_path), str(classes_path),
            str(item["object_id"]), str(item["class_id"]), str(item["start_frame"]),
            str(frame_count - 1),
            str(int(bbox["x1"])), str(int(bbox["y1"])), str(int(bbox["x2"])), str(int(bbox["y2"])),
            str(dataset_dir), str(request.get("modelId") or "base_plus"),
        ),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        # The frames on disk start at this video frame (the worker maps indexes back).
        env=child_env(REANCHOR_FRAME_OFFSET=str(frame_offset)),
    )
    finished = threading.Event()
    threading.Thread(
        target=stop_child_on_cancel,
        args=(ctx, process, finished, log_file, operation_id, tenant_id),
        daemon=True,
    ).start()

    tail: deque[str] = deque(maxlen=legacy.MAX_CAPTURED_OUTPUT_LINES)
    mapper = WorkerEventMapper()
    seq = 0
    try:
        assert process.stdout is not None
        for line in process.stdout:
            text = line.rstrip("\r\n")
            if not text:
                continue
            tail.append(text)
            legacy._append_job_log(log_file, operation_id, text)
            for mapped in mapper.process(text):
                seq += 1
                legacy._publish(operation_id, mapped.level.value, mapped.event, mapped.message,
                                tenant_id=tenant_id, seq=seq, **mapped.metadata)
        process.wait()
    finally:
        finished.set()
        if process.poll() is None:
            process.kill()

    if ctx.cancelled:
        raise Cancelled()
    if process.returncode != 0:
        legacy._write_job_log(
            log_file, operation_id, f"Re-anchor worker exited with code {process.returncode}",
            level="error", event="worker_finished", nats_event="reanchor.failed",
            tenant_id=tenant_id, exit_code=process.returncode, error_category="worker_crash",
        )
        raise NonRetryable("Re-annotation failed. Check the box and try again.")


def frame_window(items: list[dict], max_span: int) -> tuple[int, int | None]:
    """The video frames an operation needs: from the earliest start to the end.

    ``max_span`` (0 = unlimited) limits how far past an item's start frame it is
    re-tracked. Returns ``(first, last)``; ``last`` is None for "to the end".
    """
    first = min(int(item["start_frame"]) for item in items)
    if max_span <= 0:
        return first, None
    return first, max(int(item["start_frame"]) for item in items) + max_span


def _extract_frames(cv2, video_path: str, frames_dir: Path, ctx: RunContext,
                    first: int = 0, last: int | None = None) -> int:
    """Write frames ``first..last`` (inclusive; to the end when ``last`` is None) as
    JPEGs named from 000000, skipping the frames before ``first`` without decoding
    them to images. Returns how many were written."""
    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise NonRetryable("The tracking video could not be opened.")
        for _ in range(first):
            if not capture.grab():
                return 0
        count = 0
        while last is None or first + count <= last:
            ok, frame = capture.read()
            if not ok:
                break
            if not cv2.imwrite(str(frames_dir / f"{count:06d}.jpg"), frame):
                raise RuntimeError(f"Could not extract source frame {first + count}.")
            count += 1
            if count % 100 == 0:
                ctx.check_cancel()
        return count
    finally:
        capture.release()
