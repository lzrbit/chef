"""Source version recorded in the adapter manifest."""

import hashlib
from pathlib import Path


def code_version(src: Path = Path(__file__).resolve().parents[1]) -> str:
    """Content hash of the package source."""
    h = hashlib.sha1()
    for f in sorted(src.rglob("*.py")):
        h.update(f.relative_to(src).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]
