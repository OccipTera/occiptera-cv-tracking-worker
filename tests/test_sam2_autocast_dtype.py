"""Regression tests: SAM 2 workers must run inference under bfloat16 autocast on CUDA.

Background (job 1077 crash): the pinned SAM 2 ref stores mask-memory
features in bfloat16 (``sam2_video_predictor.py`` casts
``maskmem_features`` to ``torch.bfloat16``) while the checkpoint loads as
float32. Without autocast, the first memory-attention cross-attention
after the prompt frame feeds bfloat16 memory into the float32 ``v_proj``
Linear layer and crashes with::

    RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float

Upstream SAM 2 runs inference under ``torch.autocast("cuda", torch.bfloat16)``
(see its ``benchmark.py``). The workers must do the same: wrap
``init_state`` / ``add_new_points_or_box`` / ``propagate_in_video`` in a
bfloat16 autocast context on CUDA, and run plain float32 on CPU.

``sam2`` and ``torch`` are not installed in the local dev environment, so
these tests parse the worker sources with the stdlib ``ast`` module and
assert the autocast guard is present — no torch import, no GPU required.
"""

import ast
from pathlib import Path

WORKERS_DIR = Path(__file__).resolve().parents[1] / "tracking_worker"

COMMON_FILE = WORKERS_DIR / "common.py"

WORKER_FILES = [
    WORKERS_DIR / "multi_object_worker.py",
    WORKERS_DIR / "reanchor_worker.py",
]


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _is_autocast_call(node):
    """True for ``torch.autocast(device_type="cuda", dtype=torch.bfloat16)``."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "autocast"):
        return False
    if not (isinstance(func.value, ast.Name) and func.value.id == "torch"):
        return False
    kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
    device_type = kwargs.get("device_type")
    dtype = kwargs.get("dtype")
    if not (isinstance(device_type, ast.Constant) and device_type.value == "cuda"):
        return False
    if not (
        isinstance(dtype, ast.Attribute)
        and dtype.attr == "bfloat16"
        and isinstance(dtype.value, ast.Name)
        and dtype.value.id == "torch"
    ):
        return False
    return True


def _is_nullcontext_call(node):
    """True for ``contextlib.nullcontext()`` (the CPU / float32 fallback)."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "nullcontext"
        and isinstance(func.value, ast.Name)
        and func.value.id == "contextlib"
    )


def _is_cuda_device_check(node):
    """True for ``device == "cuda"``."""
    return (
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "device"
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == "cuda"
    )


def _has_autocast_helper(tree, path):
    """The worker defines sam2_autocast(device) gated on device == 'cuda'.

    Returns the function node, or None if the guard is missing.
    """
    func = _find_function(tree, "sam2_autocast")
    if func is None:
        return None

    # Must take a single parameter named `device`.
    args = func.args
    if len(args.posonlyargs) + len(args.args) != 1:
        return None
    params = args.posonlyargs + args.args
    if params[0].arg != "device":
        return None

    # Must return torch.autocast(cuda, bfloat16) under `if device == "cuda"`,
    # and fall back to contextlib.nullcontext() otherwise.
    saw_cuda_branch = False
    saw_cpu_fallback = False
    for node in ast.walk(func):
        if isinstance(node, ast.If) and _is_cuda_device_check(node.test):
            for ret in ast.walk(node):
                if isinstance(ret, ast.Return) and _is_autocast_call(ret.value):
                    saw_cuda_branch = True
        if isinstance(node, ast.Return) and _is_nullcontext_call(node.value):
            saw_cpu_fallback = True

    if not (saw_cuda_branch and saw_cpu_fallback):
        return None
    return func


def _with_uses_sam2_autocast(with_node):
    """True if the With item is `sam2_autocast(device)`."""
    for item in with_node.items:
        call = item.context_expr
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "sam2_autocast"
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "device"
        ):
            return True
    return False


def _find_inference_calls(tree):
    """All predictor.init_state / add_new_points_or_box / propagate_in_video calls."""
    target_attrs = {"init_state", "add_new_points_or_box", "propagate_in_video"}
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in target_attrs
            and isinstance(func.value, ast.Name)
            and func.value.id == "predictor"
        ):
            calls.append(node)
    return calls


def _imports_sam2_autocast_from_common(tree):
    """True if the module has `from common import ... sam2_autocast ...` (or from tracking_worker.common)."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module not in ("common", "tracking_worker.common"):
            continue
        for alias in node.names:
            if alias.name == "sam2_autocast":
                return True
    return False


def _parent_map(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    return parents


def _nearest_ancestor(node, parents, pred):
    current = node
    while id(current) in parents:
        current = parents[id(current)]
        if pred(current):
            return current
    return None


# ---------------------------------------------------------------------------
# The guard itself: sam2_autocast(device) exists in common.py and is imported.
# ---------------------------------------------------------------------------


def test_worker_files_exist():
    assert COMMON_FILE.is_file(), f"missing common file: {COMMON_FILE}"
    for path in WORKER_FILES:
        assert path.is_file(), f"missing worker file: {path}"


def test_common_has_cuda_gated_autocast_helper():
    tree = _parse(COMMON_FILE)
    func = _has_autocast_helper(tree, COMMON_FILE)
    assert func is not None, (
        "common.py must define sam2_autocast(device) that returns "
        "torch.autocast(device_type='cuda', dtype=torch.bfloat16) when "
        "device == 'cuda' and contextlib.nullcontext() otherwise"
    )


def test_multi_object_worker_imports_sam2_autocast():
    tree = _parse(WORKER_FILES[0])
    assert _imports_sam2_autocast_from_common(tree), (
        "multi_object_worker.py must import sam2_autocast from common"
    )


def test_reanchor_worker_imports_sam2_autocast():
    tree = _parse(WORKER_FILES[1])
    assert _imports_sam2_autocast_from_common(tree), (
        "reanchor_worker.py must import sam2_autocast from common"
    )


# ---------------------------------------------------------------------------
# The crash site: every SAM 2 inference call must sit inside the guard.
# ---------------------------------------------------------------------------


def _assert_inference_calls_wrapped(path):
    tree = _parse(path)
    parents = _parent_map(tree)
    calls = _find_inference_calls(tree)
    assert calls, f"{path.name}: no predictor inference calls found"
    for call in calls:
        method_name = call.func.attr
        with_node = _nearest_ancestor(
            call, parents, lambda n: isinstance(n, ast.With)
        )
        assert with_node is not None, (
            f"{path.name}: predictor.{method_name}(...) is not wrapped in "
            "a `with` block — the bfloat16 mask-memory vs float32 weight "
            "dtype crash (job 1077) will recur"
        )
        assert _with_uses_sam2_autocast(with_node), (
            f"{path.name}: predictor.{method_name}(...) must be wrapped in "
            "`with sam2_autocast(device):` so CUDA inference runs under "
            "bfloat16 autocast"
        )


def test_multi_object_worker_inference_wrapped_in_autocast():
    _assert_inference_calls_wrapped(WORKER_FILES[0])


def test_reanchor_worker_inference_wrapped_in_autocast():
    _assert_inference_calls_wrapped(WORKER_FILES[1])
