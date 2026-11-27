"""The tracking worker: SAM 2 tracking and re-anchoring on a GPU.

    python -m tracking_worker.main
"""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from cvf_core.worker.main import run_worker

DEFAULT_QUEUES = "jobs-tracking,jobs-reanchor"


def load_handlers() -> dict:
    from tracking_worker.handlers.reanchor import run_reanchor
    from tracking_worker.handlers.selftest import run_selftest
    from tracking_worker.handlers.tracking import run_tracking
    return {
        JobKind.TRACKING_RUN: run_tracking,
        JobKind.REANCHOR_RUN: run_reanchor,
        # Machine-only: a GPU check the connector starts (never queued in the cloud, so it is not among DEFAULT_QUEUES).
        JobKind.COMPUTE_SELFTEST: run_selftest,
    }


def main() -> None:
    run_worker(DEFAULT_QUEUES, load_handlers)


if __name__ == "__main__":
    main()
