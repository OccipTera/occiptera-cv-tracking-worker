"""Model checkpoint files on disk (no torch import, so it is cheap to test).

The default SAM 2 checkpoint is baked into the tracking image. Any other one is fetched the
first time a job asks for it, checked against the SHA-256 in the model catalogue, and kept on
the checkpoint volume so the next job (and the next container) finds it.
"""

from __future__ import annotations

from cvf_core.downloads import DownloadError, ensure_file, file_sha256

__all__ = ["CheckpointError", "ensure_checkpoint", "file_sha256"]


class CheckpointError(RuntimeError):
    """The checkpoint is missing and cannot be fetched, or what was fetched is not the expected file."""


def ensure_checkpoint(path: str, url: str, sha256: str, *, opener=None, timeout: float = 60.0) -> str:
    """Return ``path`` once the file exists, downloading it from ``url`` first when it does not.

    The download goes to a temporary name beside the target and is moved into place only after its
    SHA-256 matches, so a partial or wrong file is never used and two workers fetching at once cannot
    leave a torn file.
    """
    kwargs: dict = {"timeout": timeout}
    if opener is not None:
        kwargs["opener"] = opener
    try:
        return ensure_file(path, url, sha256, **kwargs)
    except DownloadError as exc:
        raise CheckpointError(str(exc)) from exc
