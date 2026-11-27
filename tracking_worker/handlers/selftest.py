"""The ``compute.selftest`` canary: a small GPU check that uses only the generic path.

It allocates a little GPU memory, runs a few CUDA operations, writes one small result blob and reports progress. Nothing in it is specific
to tracking or training: it reads its parameters from the request document, reaches storage only through ``worker_blob_client()``,
and reports through the :class:`RunContext`. That is the point: if the descriptor, the broker, the assigned mode or the connector's
runtime has grown a workload-specific assumption, this run fails where the real ones would. The tray's "Run checks" starts it as the GPU
test, and the end-to-end tests run it first. It is machine-only (never queued in the cloud) and never offered in a picker.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from cvf_core.settings.tunables import get_tunables
from cvf_core.worker.artifacts import worker_blob_client
from cvf_core.worker.runner import NonRetryable, RunContext

# How much GPU memory the check asks for, in MiB, unless the request names another amount (never more than a fraction of the card).
DEFAULT_ALLOCATION_MB = 256
MAX_ALLOCATION_MB = 1024
MATMUL_ROUNDS = 8


def run_selftest(ctx: RunContext) -> dict[str, Any]:
    """Check the GPU, write the result next to the run, and return what was found."""
    started = time.monotonic()
    ctx.report("checking", 0.0)
    ctx.check_cancel()
    request = ctx.request
    allocation_mb = _allocation_mb(request.get("allocationMb"))

    report = _gpu_report(allocation_mb, ctx.report, ctx.check_cancel)
    report["elapsedSeconds"] = round(time.monotonic() - started, 3)

    # The one result blob: the only place this workload may write is ``requests/selftest/{run id}/``.
    key = f"selftest/{ctx.attempt_id}/result.json"
    worker_blob_client().upload_bytes(
        json.dumps(report, sort_keys=True).encode("utf-8"), get_tunables().job_requests_container, key, "application/json",
    )
    ctx.report("checking", 100.0)
    return report


def _allocation_mb(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return DEFAULT_ALLOCATION_MB
    return min(value, MAX_ALLOCATION_MB)


def _gpu_report(allocation_mb: int, report: Callable[..., None], check_cancel: Callable[[], None]) -> dict[str, Any]:
    """Run the CUDA operations on the first visible GPU. Replaced in tests, so no test touches a GPU."""
    try:
        import torch
    except ImportError as exc:  # the bundle always carries PyTorch; a missing one means a broken bundle
        raise NonRetryable("This machine's runtime has no PyTorch. Reinstall or update the connector.") from exc

    if not torch.cuda.is_available():
        raise NonRetryable("No usable NVIDIA GPU was found. Check the driver and that the GPU is allowed for the connector.")

    device = torch.device("cuda", 0)
    properties = torch.cuda.get_device_properties(device)
    report("checking", 10.0)
    check_cancel()

    # Memory: take the amount asked for, touch it, give it back.
    elements = allocation_mb * 1024 * 1024 // 4
    block = torch.empty(elements, dtype=torch.float32, device=device)
    block.fill_(1.0)
    torch.cuda.synchronize(device)
    allocated_mb = block.numel() * 4 // (1024 * 1024)
    del block
    report("checking", 40.0)
    check_cancel()

    # Compute: a few matrix products, checked against a value that is known exactly.
    side = 512
    left = torch.full((side, side), 0.5, device=device)
    right = torch.full((side, side), 2.0, device=device)
    result = left
    for _ in range(MATMUL_ROUNDS):
        result = (left @ right) / side
        check_cancel()
    torch.cuda.synchronize(device)
    if not bool(torch.allclose(result, torch.full_like(result, 1.0))):
        raise NonRetryable("The GPU returned a wrong answer in the self-test. Update the NVIDIA driver and try again.")
    report("checking", 80.0)

    return {
        "device": properties.name,
        "computeCapability": f"{properties.major}.{properties.minor}",
        "totalMemoryMb": int(properties.total_memory // (1024 * 1024)),
        "allocatedMb": int(allocated_mb),
        "matmulRounds": MATMUL_ROUNDS,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda or ""),
    }
