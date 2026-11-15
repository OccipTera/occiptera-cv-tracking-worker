"""Model checkpoint files on disk (no torch import, so it is cheap to test).

The default SAM 2 checkpoint is baked into the tracking image. Any other one is fetched the
first time a job asks for it, checked against the SHA-256 in the model catalogue, and kept on
the checkpoint volume so the next job (and the next container) finds it.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024


class CheckpointError(RuntimeError):
    """The checkpoint is missing and cannot be fetched, or what was fetched is not the expected file."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_checkpoint(path: str, url: str, sha256: str, *, opener=urllib.request.urlopen, timeout: float = 60.0) -> str:
    """Return ``path`` once the file exists, downloading it from ``url`` first when it does not.

    The download goes to a temporary name beside the target and is moved into place only after its
    SHA-256 matches, so a partial or wrong file is never used and two workers fetching at once cannot
    leave a torn file.
    """
    target = Path(path)
    if target.is_file():
        return str(target)
    if not url or not sha256:
        raise CheckpointError(f"Checkpoint {target.name} is not at {target.parent} and the catalogue has no download for it.")
    if not url.startswith("https://"):
        raise CheckpointError(f"Refusing to download {target.name} over a non-https address.")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        with opener(url, timeout=timeout) as response, open(temporary, "wb") as out:
            for block in iter(lambda: response.read(CHUNK), b""):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256.lower():
            raise CheckpointError(f"Downloaded {target.name} does not match its expected SHA-256; it was discarded.")
        os.replace(temporary, target)
    except CheckpointError:
        raise
    except OSError as exc:
        raise CheckpointError(f"Could not download {target.name}: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)
