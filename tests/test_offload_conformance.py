"""Offload conformance: the real tracking and re-anchor handlers run through core's
kit (``assert_offloadable``) in assigned mode, with the kind's declared scope enforced
by the fake broker (design 01 §2.3). The heavy parts are faked — the SAM 2 child
process and the cv2 frame extraction — but staging, the video download, the cache and
the publish are the handler's own code against the kit's scope-enforcing client, so a
handler that reaches outside its scope fails here instead of on a user's machine.
"""

import re
import sys
import types
from pathlib import Path

import pytest

from cvf_core.domain.workloads import WORKLOADS_PATH, parse_workloads
from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import ScopeViolation, assert_offloadable
from tracking_worker.handlers import reanchor as reanchor_handler
from tracking_worker.handlers import tracking as tracking_handler

# The kit resolves the run's folders from the environment it sets itself, but the
# video cache directory is fixed when job_io is imported: point it at a scratch
# folder outside the run tree (the connector's persistent cache lives outside the
# run folder too), and clear it between tests so the cache-reuse leg stays honest.
VIDEO_CACHE_BASE = Path(__file__).resolve().parent / ".offload-video-cache"


@pytest.fixture(autouse=True)
def _clean_video_cache():
    import shutil

    shutil.rmtree(VIDEO_CACHE_BASE, ignore_errors=True)
    yield
    shutil.rmtree(VIDEO_CACHE_BASE, ignore_errors=True)


# -- the request fixtures: shaped as the API writes them ----------------------


def _tracking_request():
    """The tracking request document (start_tracking)."""
    return {
        "job_id": "1001",
        "tenant_id": "user-1",
        "video_key": "1001/clip.mp4",
        "video_container": "source-videos",
        "dataset_container": "tracking-datasets",
        "output_dir": "/opt/uploads/tracking/1001",
        "objects": [{"id": 1, "class_id": 0, "class_name": "car",
                     "bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 220}}],
        "merge": False,
        "object_ids": [1],
        "all_objects": [{"id": 1, "class_id": 0, "class_name": "car"}],
        "classes": {"0": "car"},
        "modelId": "base_plus",
    }


def _reanchor_request():
    """The re-anchor request document (start_reanchors)."""
    return {
        "type": "reanchor",
        "job_id": "reanchor-0123456789abcdef",
        "dataset_job_id": "1001",
        "tenant_id": "user-1",
        "video_key": "1001/clip.mp4",
        "video_container": "source-videos",
        "dataset_container": "tracking-datasets",
        "output_dir": "/opt/uploads/tracking/1001",
        "objects": [{"id": 1, "class_id": 0}],
        "classes": {"0": "car"},
        "object_id": 1,
        "class_id": 0,
        "start_frame": 10,
        "bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 220},
        "items": [{"object_id": 1, "class_id": 0, "start_frame": 10,
                   "bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 220}}],
        "modelId": "base_plus",
    }


# -- the fakes: the child process and the cv2 frame extraction ----------------

TRACKING_LINES = [
    "Objects: 1 prompt box",
    "Video: 4 frames, 640x480 at 25.0 FPS",
    "Frame 0:", "Frame 1:", "Frame 2:", "Frame 3:",
    "Completed 4/4 frames.",
    "Total annotations: 42",
]

REANCHOR_LINES = ["Re-anchoring object 1 from frame 10.", "Completed 4/4 frames."]


def _dataset_files():
    """A two-frame, one-object dataset the child writes (the real one is PNGs)."""
    return (
        ("labels/000000.txt", b"0 0.5 0.5 0.2 0.2\n"),
        ("labels/000001.txt", b"0 0.5 0.5 0.2 0.2\n"),
        ("masks/000000_obj1.png", b"mask-a"),
        ("masks/000001_obj1.png", b"mask-b"),
    )


class FakeProcess:
    """The SAM 2 child process: the scripted stdout of the model run, and (for the
    tracking run) the dataset written into the output folder the handler passed it,
    so the publish step really uploads files through the broker."""

    def __init__(self, args):
        self.returncode = 0
        self.stdout = iter(TRACKING_LINES if "multi_object_worker" in args[1] else REANCHOR_LINES)
        if "multi_object_worker" in args[1]:
            # The child writes its dataset into the output folder (args[5], after
            # the script, the video and the objects/classes files).
            output_dir = Path(args[5])
            for relative, data in _dataset_files():
                path = output_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


class _FakeCapture:
    """The cv2.VideoCapture stand-in: a fixed number of readable frames."""

    def __init__(self, video_path, count=4):
        self._video_path = video_path
        self._count = count
        self._index = 0

    def isOpened(self):
        return Path(self._video_path).is_file()

    def grab(self):
        return self._index < self._count

    def read(self):
        if self._index >= self._count:
            return False, None
        self._index += 1
        return True, b"frame"

    def release(self):
        pass


def _fake_cv2():
    """A cv2 module that writes real (tiny) JPEGs, so the frame files the handler
    stages and publishes exist on disk."""
    module = types.ModuleType("cv2")

    def capture(video_path):
        return _FakeCapture(video_path)

    def imwrite(path, frame):
        Path(path).write_bytes(b"\xff\xd8fake-jpeg")
        return True

    module.VideoCapture = capture
    module.imwrite = imwrite
    return module


# -- the conformance tests ----------------------------------------------------


def _seed_inputs(store, request):
    """The run's inputs in the kit's fake store, under the real container names:
    the video and the job's dataset (the re-anchor stages it)."""
    store.upload_bytes(b"fake-video-bytes", request["video_container"], request["video_key"])
    job_id = request.get("dataset_job_id") or request["job_id"]
    for relative, data in _dataset_files():
        store.upload_bytes(data, request["dataset_container"], f"{job_id}/{relative}")


def _run_and_require_completion(handler):
    """The kit's conformance legs, plus the proof that the happy-path leg really
    completed: the kit reports a crashed handler as a failed run without raising,
    so a fixture whose handler dies early would pass otherwise."""

    def wrapper(ctx, env):
        _seed_inputs(env.blob._store, ctx.request)
        result = handler(ctx)
        if not ctx.cancelled:
            assert result is not None, "the happy-path leg must complete the run"
        return result

    return wrapper


def _tracking(ctx, env):
    return _run_and_require_completion(tracking_handler.run_tracking)(ctx, env)


def _reanchor(ctx, env):
    return _run_and_require_completion(reanchor_handler.run_reanchor)(ctx, env)


def _install_fakes(monkeypatch, *, use_cv2):
    monkeypatch.setenv("SAM2_VIDEO_CACHE_DIR", str(VIDEO_CACHE_BASE / "videos"))
    monkeypatch.setattr(
        tracking_handler.subprocess, "Popen",
        lambda args, **kwargs: FakeProcess(args),
    )
    monkeypatch.setattr(
        reanchor_handler.subprocess, "Popen",
        lambda args, **kwargs: FakeProcess(args),
    )
    if use_cv2:
        monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())


def test_the_tracking_handler_passes_the_offload_conformance(monkeypatch):
    """The real run_tracking, end to end (video download, cache, publish) in
    assigned mode, touches only what tracking.run declares."""
    _install_fakes(monkeypatch, use_cv2=False)
    assert_offloadable(JobKind.TRACKING_RUN, _tracking, _tracking_request(), job_id="1001", run_id="a1")


def test_the_reanchor_handler_passes_the_offload_conformance(monkeypatch):
    """The real run_reanchor (dataset staging, frame extraction, publish of the
    corrected dataset) touches only what reanchor.run declares."""
    _install_fakes(monkeypatch, use_cv2=True)
    assert_offloadable(JobKind.REANCHOR_RUN, _reanchor, _reanchor_request(), job_id="1001", run_id="a1")


def test_the_tracking_fixture_is_not_vacuous_when_the_datasets_write_rule_is_removed(monkeypatch):
    """With the descriptor's datasets write rule gone, the same handler run fails
    with the kit's scope error: the fixture really exercises the declared scope."""
    import cvf_core.domain.workloads as workloads

    text = WORKLOADS_PATH.read_text(encoding="utf-8")
    # Empty the tracking.run write rules: the descriptor stays valid but grants no write at all.
    changed = re.sub(r"(?m)^      write:\n(?:^        - \{.*\}\n)*", "      write: []\n", text, count=1)
    assert changed != text
    monkeypatch.setattr(workloads, "load_workloads", lambda: parse_workloads(changed))

    _install_fakes(monkeypatch, use_cv2=False)
    with pytest.raises(ScopeViolation, match="write .* is outside the scope"):
        assert_offloadable(JobKind.TRACKING_RUN, _tracking, _tracking_request(), job_id="1001", run_id="a1")
