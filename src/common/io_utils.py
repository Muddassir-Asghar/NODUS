"""Small shared IO helpers."""

import hashlib
from pathlib import Path
from typing import Optional


def file_sha256(path: Path) -> Optional[str]:
    """SHA-256 of a file (None if missing). Used to pair a checkpoint with its embedder."""
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
