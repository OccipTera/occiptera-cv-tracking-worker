"""The tracking handler turns the model's stdout into catalogue events (queue dispatch)."""

import threading

from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io as legacy
from cvf_core.worker.runner import RunContext
from tracking_worker.handlers import tracking as handler


def test_stdout_lines_map_to_catalogue_events(monkeypatch):
    scripted = [
        "Objects: 1 prompt box",
        "Video: 4 frames, 640x480 at 25.0 FPS",
        "Frame 0:", "Frame 1:", "Frame 2:", "Frame 3:",
        "Completed 4/4 frames.",
        "Total annotations: 42",
    ]

    class FakeProcess:
        returncode = 0

        def __init__(self) -> None:
            self.stdout = iter(scripted)

        def wait(self):
            return 0

        def poll(self):
            return 0

    events: list[dict] = []
    request = {"job_id": "j3", "tenant_id": "1001", "objects": [], "classes": {}, "output_dir": "ignored",
               "modelId": "base_plus"}
    ctx = RunContext("j3", "attempt", JobKind.TRACKING_RUN, request, threading.Event(), _emit=events.append)

    monkeypatch.setattr(handler.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(legacy, "_resolve_video_local", lambda *a, **k: "/tmp/video.mp4")
    monkeypatch.setattr(legacy, "_publish_dataset", lambda *a, **k: None)
    monkeypatch.setattr(legacy, "_remove_cached_video", lambda *a, **k: None)

    result = handler.run_tracking(ctx)

    assert result == {"frames": 4, "totalFrames": 4}
    names = [e["event"] for e in events]
    assert "tracking.started" in names
    assert "worker.output" not in names
    assert "tracking.progress" in names
    assert "tracking.completed" in names
    # Per-frame lines never reach the live stream.
    assert not any(e["message"].startswith("Frame ") for e in events)
    # Nothing a user sees names a path, an exit code or a tool: only fixed, plain sentences.
    messages = " | ".join(e["message"] for e in events)
    for bad in ("exit", "code 0", "/tmp", "video.mp4", "Objects:", "prompt box"):
        assert bad not in messages, messages
    assert ctx.snapshot()["progress"] is not None
