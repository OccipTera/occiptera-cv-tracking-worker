"""Tracking handler for the queue runner.

Same work as the legacy file poller's ``run_job`` - download the video, run
``multi_object_worker.py`` as a child process, publish the dataset - but driven
by a :class:`~cvf_core.worker.runner.RunContext`: progress goes to the heartbeat, a
cancel terminates the child, and all scratch lives in a private temp directory
(no shared volume, no API-side paths).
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
from cvf_core.worker import job_io as legacy
from cvf_core.worker.children import child_command
from cvf_core.worker.events import legacy_sink
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from tracking_worker.dataset_merge import merge_subset

SCRIPT_DIR = Path(__file__).resolve().parents[1]  # the one-shot SAM 2 scripts live next to the handlers package
CANCEL_KILL_GRACE_SECONDS = 15

# One of these per processed frame, e.g. ``Frame 41: 3 objects``. The model's
# progress bars restart for every 360-frame chunk (and a finished bar reads
# 100%), so progress is derived from the frame counter, which only moves forward.
_FRAME_LINE = re.compile(r"Frame (\d+):")
# The real frame count, printed once up front. The shared log mapper overwrites
# its own total with each chunk-sized progress bar, so it cannot be used here.
_VIDEO_LINE = re.compile(r"Video: (\d+) frames")


def run_tracking(ctx: RunContext) -> dict:
    legacy.EVENT_SINK = legacy_sink(ctx.emit, "tracking")
    try:
        return _run_tracking(ctx)
    finally:
        legacy.EVENT_SINK = None


def _run_tracking(ctx: RunContext) -> dict:
    request = dict(ctx.request)
    job_id = str(request["job_id"])
    tenant_id = request.get("tenant_id")

    with tempfile.TemporaryDirectory(prefix=f"sam2-{job_id}-") as scratch:
        scratch_dir = Path(scratch)
        log_file = scratch_dir / "worker.log.jsonl"
        # The request output_dir is an API-side path; the worker writes its
        # dataset into private scratch and publishes it to blob.
        output_dir = scratch_dir / "dataset"
        output_dir.mkdir()
        request["output_dir"] = str(output_dir)

        legacy._write_job_log(
            log_file, job_id, "Worker process starting",
            event="worker_started", nats_event="tracking.started", tenant_id=tenant_id,
        )
        ctx.report("downloading", 0.0)
        ctx.check_cancel()
        try:
            video_path = legacy._resolve_video_local(request, job_id, log_file, tenant_id=tenant_id)
        except ValueError as exc:
            raise NonRetryable("The source video reference is invalid.") from exc
        except FileNotFoundError as exc:
            raise NonRetryable("The source video could not be found.") from exc
        except BlobModifiedError as exc:
            raise NonRetryable("video.modified") from exc

        try:
            objects_path = scratch_dir / "objects.json"
            classes_path = scratch_dir / "classes.json"
            objects_path.write_text(json.dumps(request["objects"]), encoding="utf-8")
            classes_path.write_text(json.dumps(request["classes"]), encoding="utf-8")

            # A run for only some objects adds to the dataset that is already there: stage it first, so the
            # other objects' masks are kept and labels can be rebuilt from every mask.
            staged_dir = _stage_existing(ctx, request, job_id, scratch_dir) if request.get("merge") else None

            ctx.report("tracking", 0.0)
            process = subprocess.Popen(
                child_command(
                    "tracking_worker.multi_object_worker", SCRIPT_DIR / "multi_object_worker.py",
                    video_path, str(objects_path), str(classes_path),
                    request["output_dir"], request["modelId"],
                ),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            finished = threading.Event()
            threading.Thread(
                target=stop_child_on_cancel,
                args=(ctx, process, finished, log_file, job_id, tenant_id),
                daemon=True,
            ).start()

            output_tail: deque[str] = deque(maxlen=legacy.MAX_CAPTURED_OUTPUT_LINES)
            mapper = WorkerEventMapper()
            seq = 0
            high_water = 0
            video_total = 0
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    text = line.rstrip("\r\n")
                    if not text:
                        continue
                    output_tail.append(text)
                    legacy._append_job_log(log_file, job_id, text)
                    emitted = False
                    for mapped in mapper.process(text):
                        seq += 1
                        emitted = True
                        legacy._publish(job_id, mapped.level.value, mapped.event, mapped.message,
                                        tenant_id=tenant_id, seq=seq, **mapped.metadata)
                    if not emitted:
                        if mapper.progress_tick_due():
                            seq += 1
                            mapper.mark_progress_emitted(mapper.percent)
                            legacy._publish(
                                job_id, "info", "tracking.progress",
                                f"Progress: {mapper.current_frame}/{mapper.total_frames or '?'} frames ({round(mapper.percent)}%).",
                                tenant_id=tenant_id, seq=seq, **mapper.progress_metadata(),
                            )
                    else:
                        mapper.mark_progress_emitted(mapper.percent)
                    video_match = _VIDEO_LINE.search(text)
                    if video_match:
                        video_total = int(video_match.group(1))
                    frame_match = _FRAME_LINE.search(text)
                    if frame_match and video_total:
                        high_water = max(high_water, int(frame_match.group(1)) + 1)
                        # Leave headroom for publishing; completion sets 100.
                        ctx.report(
                            "tracking", min(98.0, 100.0 * high_water / video_total),
                            high_water, video_total,
                        )
                process.wait()
            finally:
                finished.set()
                if process.poll() is None:
                    process.kill()

            if ctx.cancelled:
                raise Cancelled()
            if process.returncode != 0:
                legacy._write_job_log(
                    log_file, job_id, f"Worker process exited with code {process.returncode}",
                    level="error", event="worker_finished", nats_event="tracking.failed",
                    tenant_id=tenant_id, exit_code=process.returncode, error_category="worker_crash",
                )
                # A crash of the model process (out of memory, bad input) will
                # not heal on retry; fail it once with a clear message.
                raise NonRetryable("Tracking failed. Check the video and objects, or try a smaller model.")

            ctx.report("publishing", 99.0)
            ctx.check_cancel()
            # Blob errors propagate as ordinary exceptions -> retryable.
            if request.get("merge") and staged_dir is not None:
                _publish_merged(request, job_id, log_file, scratch_dir, staged_dir)
            else:
                # The review index lets the API serve Review without downloading the dataset.
                write_review_index(request["output_dir"])
                legacy._publish_dataset(request, job_id, log_file)
            legacy._write_job_log(
                log_file, job_id, f"Worker process exited with code {process.returncode}",
                event="worker_finished", nats_event="worker.output", tenant_id=tenant_id,
            )
            return {"frames": high_water, "totalFrames": video_total}
        finally:
            legacy._remove_cached_video(request, job_id)


def _stage_existing(ctx: RunContext, request: dict, job_id: str, scratch_dir: Path) -> Path:
    """Download what a merge needs from the job's dataset: every mask, the objects list and the review index."""
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    settings = load_worker_settings()
    container = request.get("dataset_container") or settings.blob.dataset_container
    staged = scratch_dir / "merge" / job_id / "dataset"
    staged.mkdir(parents=True)
    ctx.report("staging", 1.0)

    def include(relative: str) -> bool:
        return relative == "objects.json" or relative == "review/index.json" or relative.startswith("masks/")

    StagingArea(legacy._blob_client(), settings).stage_prefix(container, keys.dataset_prefix(job_id), staged, include=include)
    return staged


def _publish_merged(request: dict, job_id: str, log_file: Path, scratch_dir: Path, staged_dir: Path) -> None:
    """Fold the new masks into the staged dataset and publish only what changed, deleting the masks that went."""
    subset_dir = Path(request["output_dir"])
    objects = list(request.get("all_objects") or [])
    merged = merge_subset(staged_dir, subset_dir, {int(i) for i in request.get("object_ids") or []}, objects)
    if merged.frame_count:
        if not update_review_index(staged_dir, 0, merged.frame_count - 1):
            write_review_index(staged_dir)
    publish_request = dict(request, output_dir=str(staged_dir))
    legacy._publish_dataset(
        publish_request, job_id, log_file, delete_missing=False, delete_paths=tuple(merged.removed_masks)
    )


def stop_child_on_cancel(ctx, process, finished, log_file, job_id, tenant_id) -> None:
    """Terminate the model process when the run is cancelled (or the lease is lost)."""
    while not finished.is_set():
        if ctx.cancel_event.wait(0.5):
            if process.poll() is None:
                legacy._write_job_log(
                    log_file, job_id, "Tracking job stopped by user.", level="warning",
                    event="job_stopped", nats_event="job.stopped", tenant_id=tenant_id,
                )
                process.terminate()
                try:
                    process.wait(CANCEL_KILL_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
            return
