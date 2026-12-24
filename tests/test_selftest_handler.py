"""The compute.selftest canary: the generic path only, and no GPU in these tests (the CUDA part is replaced)."""

from __future__ import annotations

import json
import threading

import pytest

from cvf_core.queue.messages import JobKind
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from tracking_worker.handlers import selftest


def _ctx(request=None, attempt_id="a1") -> RunContext:
    reports: list[tuple] = []
    ctx = RunContext("1001", attempt_id, JobKind.COMPUTE_SELFTEST, request or {}, threading.Event())
    ctx.report = lambda stage="", progress=None, **_: reports.append((stage, progress))  # type: ignore[method-assign]
    ctx.reports = reports  # type: ignore[attr-defined]
    return ctx


FAKE_REPORT = {"device": "Fake GPU", "computeCapability": "8.6", "totalMemoryMb": 24576, "allocatedMb": 256, "matmulRounds": 8,
               "torch": "2.13.0", "cuda": "12.8"}


@pytest.fixture()
def fake_gpu(monkeypatch):
    calls = []

    def fake(allocation_mb, report, check_cancel):
        calls.append(allocation_mb)
        report("checking", 40.0)
        check_cancel()
        return dict(FAKE_REPORT)

    monkeypatch.setattr(selftest, "_gpu_report", fake)
    return calls


def test_the_result_is_written_under_the_runs_own_folder_and_returned(worker_env, fake_gpu, monkeypatch):
    monkeypatch.setattr(selftest, "worker_blob_client", lambda: worker_env.blob_client)
    from cvf_core.settings.tunables import get_tunables

    container = get_tunables().job_requests_container
    worker_env.blob_client.ensure_containers([container])
    ctx = _ctx(attempt_id="run-42")
    result = selftest.run_selftest(ctx)
    assert result["device"] == "Fake GPU" and "elapsedSeconds" in result
    stored = json.loads(worker_env.blob_client.download_bytes(container, "selftest/run-42/result.json"))
    assert stored["device"] == "Fake GPU" and stored["allocatedMb"] == 256
    assert ctx.reports[0] == ("checking", 0.0) and ctx.reports[-1] == ("checking", 100.0)


def test_the_allocation_comes_from_the_request_and_is_bounded(worker_env, fake_gpu, monkeypatch):
    monkeypatch.setattr(selftest, "worker_blob_client", lambda: worker_env.blob_client)
    from cvf_core.settings.tunables import get_tunables

    worker_env.blob_client.ensure_containers([get_tunables().job_requests_container])
    for asked, used in ((None, 256), (128, 128), (10**9, 1024), (-5, 256), (True, 256), ("big", 256)):
        fake_gpu.clear()
        selftest.run_selftest(_ctx({"allocationMb": asked}))
        assert fake_gpu == [used]


def test_no_usable_gpu_ends_the_run_with_a_sentence_and_no_retry(monkeypatch):
    def none(allocation_mb, report, check_cancel):
        raise NonRetryable("No usable NVIDIA GPU was found. Check the driver.")

    monkeypatch.setattr(selftest, "_gpu_report", none)
    with pytest.raises(NonRetryable, match="No usable NVIDIA GPU"):
        selftest.run_selftest(_ctx())


def test_a_cancel_stops_it_before_anything_is_written(worker_env, fake_gpu, monkeypatch):
    monkeypatch.setattr(selftest, "worker_blob_client", lambda: worker_env.blob_client)
    from cvf_core.settings.tunables import get_tunables

    worker_env.blob_client.ensure_containers([get_tunables().job_requests_container])
    ctx = _ctx()
    ctx.cancel_event.set()
    with pytest.raises(Cancelled):
        selftest.run_selftest(ctx)
    assert list(worker_env.blob_client.list_blobs(get_tunables().job_requests_container, "selftest/")) == []


def test_the_canary_is_a_machine_only_handler():
    from tracking_worker.main import DEFAULT_QUEUES, load_handlers

    assert JobKind.COMPUTE_SELFTEST in load_handlers()
    assert "selftest" not in DEFAULT_QUEUES  # never queued in the cloud: only a connector starts it


def test_the_canary_passes_the_offload_conformance_kit(fake_gpu):
    from cvf_core.testing.offload import assert_offloadable

    def handler(ctx, env):
        return selftest.run_selftest(ctx)

    assert_offloadable(JobKind.COMPUTE_SELFTEST, handler, {})


def test_no_cuda_work_happens_outside_the_replaceable_function():
    # The tests above replace _gpu_report; if the handler did CUDA elsewhere they would touch the GPU.
    import inspect

    source = inspect.getsource(selftest.run_selftest)
    assert "torch" not in source and "cuda" not in source.lower()
