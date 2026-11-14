"""Phase 4: the tracking poller's dual-write logging (NATS + JSONL fallback).

The process-wide worker publisher is swapped for a fake-transport instance
so no live delivery is needed.
"""

import json
import time
from pathlib import Path

import pytest

from common_logging.worker_log import get_worker_publisher, reset_worker_publisher
from workers.services import tracking_service as ts


class FakeTransport:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.closed = False

    @property
    def connected(self) -> bool:
        return not self.closed

    async def publish(self, subject: str, data: bytes) -> None:
        self.published.append((subject, json.loads(data)))

    async def close(self) -> None:
        self.closed = True


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"condition not met within {timeout}s")


@pytest.fixture()
def fake_worker_publisher(tmp_path, monkeypatch):
    transport = FakeTransport()
    monkeypatch.setenv("TRACKING_JOBS_DIR", str(tmp_path / "jobs"))
    ts.JOBS_DIR = Path(str(tmp_path / "jobs"))
    ts.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    reset_worker_publisher()
    get_worker_publisher(
        ts.WORKER_LOG_SERVICE,
        sink=lambda payload: transport.published.append((f"logs.{payload['job_id']}", payload)),
    )
    yield transport
    reset_worker_publisher()


def test_write_job_log_dual_writes_nats_and_jsonl(fake_worker_publisher):
    log_file = ts.JOBS_DIR / "j1.log.jsonl"
    ts._write_job_log(
        log_file,
        "j1",
        "Worker process starting",
        event="worker_started",
        nats_event="tracking.started",
        tenant_id="1001",
        seq=1,
    )
    # JSONL fallback record (legacy shape preserved).
    record = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert record["job_id"] == "j1"
    assert record["event"] == "worker_started"
    assert record["message"] == "Worker process starting"

    # NATS event (catalogue name, tenant, seq).
    _wait_for(lambda: len(fake_worker_publisher.published) == 1)
    subject, payload = fake_worker_publisher.published[0]
    assert subject == "logs.j1"
    assert payload["event"] == "tracking.started"
    assert payload["tenant_id"] == "1001"
    assert payload["seq"] == 1
    assert payload["service"] == "tracking-worker"


def test_write_job_log_defaults_nats_event_to_event(fake_worker_publisher):
    ts._write_job_log(ts.JOBS_DIR / "j2.log.jsonl", "j2", "chatter", event="worker_output")
    _wait_for(lambda: len(fake_worker_publisher.published) == 1)
    subject, payload = fake_worker_publisher.published[0]
    assert subject == "logs.j2"
    assert payload["event"] == "worker_output"
    assert "tenant_id" not in payload


def test_publish_never_raises_without_publisher():
    reset_worker_publisher()
    try:
        ts._publish("j9", "info", "worker.output", "hello")  # no publisher started
    finally:
        reset_worker_publisher()


def test_stdout_lines_map_to_catalogue_events(fake_worker_publisher, monkeypatch):
    """Run the poller's stdout loop end-to-end with a fake subprocess."""
    job_id = "j3"
    request = {
        "job_id": job_id,
        "tenant_id": "1001",
        "objects": [],
        "classes": [],
        "output_dir": str(ts.JOBS_DIR / "out"),
        "modelId": "base_plus",
    }
    job_file = ts.JOBS_DIR / f"{job_id}.job.json"
    job_file.write_text(json.dumps(request), encoding="utf-8")

    scripted_lines = [
        "Objects: 1 prompt box",
        "Video: 4 frames, 640x480 at 25.0 FPS",
        "Frame 0:",
        "Frame 1:",
        "Frame 2:",
        "Frame 3:",
        "Completed 4/4 frames.",
        "Total annotations: 42",
    ]

    class FakeProcess:
        returncode = 0

        def __init__(self) -> None:
            self.stdout = iter(scripted_lines)

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(ts.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(ts, "_resolve_video_local", lambda *a, **k: "/tmp/video.mp4")
    monkeypatch.setattr(ts, "_publish_dataset", lambda *a, **k: None)
    monkeypatch.setattr(ts, "_remove_cached_video", lambda *a, **k: None)

    ts.run_job(job_file)

    # Result file written, job file consumed.
    result = json.loads((ts.JOBS_DIR / f"{job_id}.result.json").read_text(encoding="utf-8"))
    assert result["returncode"] == 0
    assert not job_file.exists()

    # JSONL fallback got the raw lines.
    log_records = [json.loads(l) for l in (ts.JOBS_DIR / f"{job_id}.log.jsonl").read_text(encoding="utf-8").splitlines()]
    messages = [r["message"] for r in log_records]
    assert "Video: 4 frames, 640x480 at 25.0 FPS" in messages
    assert "Frame 0:" in messages

    # NATS got the curated catalogue events (not the raw per-frame lines).
    _wait_for(lambda: len(fake_worker_publisher.published) >= 4)
    events = [p["event"] for _, p in fake_worker_publisher.published]
    assert "tracking.started" in events  # "Worker process starting"
    assert "worker.output" in events  # "Objects: ..."
    assert "tracking.progress" in events  # "Completed 4/4 frames."
    assert "tracking.completed" in events  # "Total annotations: 42"
    # Per-frame lines never reach NATS.
    for _, p in fake_worker_publisher.published:
        assert not p["message"].startswith("Frame ")
    # All events carry the tenant and route to the job subject.
    for subject, p in fake_worker_publisher.published:
        assert subject == f"logs.{job_id}"
        assert p["tenant_id"] == "1001"
    # seq is monotonic per job.
    seqs = [p["seq"] for _, p in fake_worker_publisher.published if p["seq"]]
    assert seqs == sorted(seqs)
