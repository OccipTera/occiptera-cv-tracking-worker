"""Phase 4: the tracking poller's dual-write logging (NATS + JSONL fallback).

The process-wide worker publisher is swapped for a fake-transport instance
so no live delivery is needed.
"""

import json
import time
from pathlib import Path

import pytest

from cvf_core.logging.worker_log import get_worker_publisher, reset_worker_publisher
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
