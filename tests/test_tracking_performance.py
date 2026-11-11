"""Regression tests for the multi-object tracking performance fixes.

Background: multi-object tracking jobs kept dying with "Tracking container
timed out" while single-object jobs ran fine. One root cause was in the
worker: ``multi_object_worker.py`` kept the full per-object SAM 2 mask-memory
bank on the GPU (``offload_state_to_cpu = device != "cuda"``). Each object
stores ~10MB/frame of maskmem features, so 5 objects x a 360 frame chunk is
~18GB — over a 16GB card, forcing CUDA to thrash or OOM. The reanchor worker
passed no offload flags at all.

The worker-side fixes: CPU state offload in both workers and single-pass
frame decoding in the multi-object worker. (The API-side watchdog fix is
covered in ``tracking_api/tests/test_tracking_watchdog.py``.)

``sam2`` and ``torch`` are not installed in the local dev environment, so
these tests parse the worker sources with the stdlib ``ast`` module and
assert the performance-critical constructs — no torch import, no GPU
required.
"""

import ast
from pathlib import Path

WORKERS_DIR = Path(__file__).resolve().parents[1]

MULTI_OBJECT_WORKER = WORKERS_DIR / "multi_object_worker.py"
REANCHOR_WORKER = WORKERS_DIR / "reanchor_worker.py"


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_constant_true(node):
    return isinstance(node, ast.Constant) and node.value is True


def _assigned_true(name, tree):
    """True when `name = True` (a plain constant assignment) exists."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return _is_constant_true(node.value)
    return False


def _init_state_calls(tree):
    """All ``predictor.init_state(...)`` call nodes in the tree."""
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "init_state":
                calls.append(node)
    return calls


def _call_kwargs(call):
    return {kw.arg: kw.value for kw in call.keywords if kw.arg}


# ---------------------------------------------------------------------------
# multi_object_worker.py — the VRAM wall
# ---------------------------------------------------------------------------


def test_worker_files_exist():
    assert MULTI_OBJECT_WORKER.is_file()
    assert REANCHOR_WORKER.is_file()


def test_multi_object_worker_offloads_state_to_cpu():
    """The per-object mask-memory bank must live in CPU RAM, not VRAM.

    The old code was ``offload_state_to_cpu = device != "cuda"`` — on a GPU
    that kept every object's memory bank on the card for the whole chunk,
    which is what made multi-object runs exhaust VRAM.
    """
    tree = _parse(MULTI_OBJECT_WORKER)
    assert _assigned_true("offload_state_to_cpu", tree), (
        "multi_object_worker.py must set offload_state_to_cpu = True "
        "unconditionally; keeping the mask-memory bank on the GPU makes "
        "VRAM usage grow with object count and stalls/OOMs multi-object runs"
    )
    assert _assigned_true("offload_video_to_cpu", tree), (
        "multi_object_worker.py must set offload_video_to_cpu = True so "
        "chunk frames do not occupy VRAM"
    )


def test_multi_object_worker_init_state_passes_offload_flags():
    tree = _parse(MULTI_OBJECT_WORKER)
    calls = _init_state_calls(tree)
    assert calls, "multi_object_worker.py: no predictor.init_state(...) call found"
    for call in calls:
        kwargs = _call_kwargs(call)
        assert "offload_video_to_cpu" in kwargs, (
            "init_state must receive offload_video_to_cpu explicitly"
        )
        assert "offload_state_to_cpu" in kwargs, (
            "init_state must receive offload_state_to_cpu explicitly"
        )


def test_multi_object_worker_does_not_empty_cuda_cache_per_chunk():
    """empty_cache() between chunks forces re-allocation + a device sync.

    With state offloaded to CPU the GPU cache is small and stable, so the
    per-chunk cache flush only costs time.
    """
    tree = _parse(MULTI_OBJECT_WORKER)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "empty_cache"
    ]
    assert not calls, (
        "multi_object_worker.py must not call torch.cuda.empty_cache() "
        "between chunks"
    )


def test_multi_object_worker_decodes_frames_once():
    """The video must not be re-read from the temporary JPEGs.

    The chunk frames are decoded once from the video; the same arrays feed
    the SAM 2 JPEGs, the previews and the empty-frame writer.
    """
    tree = _parse(MULTI_OBJECT_WORKER)
    imread_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "imread"
    ]
    assert not imread_calls, (
        "multi_object_worker.py must not cv2.imread() the temporary chunk "
        "frames — reuse the already-decoded arrays"
    )


# ---------------------------------------------------------------------------
# reanchor_worker.py — same offload contract
# ---------------------------------------------------------------------------


def test_reanchor_worker_init_state_offloads():
    """Long re-anchor ranges must not exhaust VRAM either."""
    tree = _parse(REANCHOR_WORKER)
    calls = _init_state_calls(tree)
    assert calls, "reanchor_worker.py: no predictor.init_state(...) call found"
    for call in calls:
        kwargs = _call_kwargs(call)
        assert _is_constant_true(kwargs.get("offload_video_to_cpu")), (
            "reanchor_worker.py init_state must pass offload_video_to_cpu=True"
        )
        assert _is_constant_true(kwargs.get("offload_state_to_cpu")), (
            "reanchor_worker.py init_state must pass offload_state_to_cpu=True"
        )
