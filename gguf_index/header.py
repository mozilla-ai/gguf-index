"""Read GGUF metadata from the first bytes of a remote file via HTTP range requests.

Only the header is fetched (typically a few MB), never the weights. Used by
``gguf-index outdated --diff`` to explain what changed between two revisions.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import Any, Callable

_SCALARS = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
_STRING, _ARRAY = 8, 9


class _NeedMore(Exception):
    pass


class _Reader:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise _NeedMore()
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def scalar(self, fmt: str, size: int) -> Any:
        return struct.unpack("<" + fmt, self.take(size))[0]

    def string(self) -> str:
        return self.take(self.scalar("Q", 8)).decode("utf-8", "replace")

    def value(self, vtype: int) -> Any:
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            etype, count = self.scalar("I", 4), self.scalar("Q", 8)
            if etype in _SCALARS and etype != 7:
                raw = self.take(_SCALARS[etype][1] * count)
            else:
                raw = repr([self.value(etype) for _ in range(count)]).encode()
            # Arrays (vocab, merges, scores) are summarised by length + digest.
            return ("array", etype, count, hashlib.sha256(raw).hexdigest()[:16])
        fmt, size = _SCALARS[vtype]
        return self.scalar(fmt, size)


@dataclass
class GGUFHeader:
    metadata: dict[str, Any]
    tensors: list[tuple[str, tuple[int, ...], int, int]] = field(default_factory=list)
    data_offset: int = 0


def parse_header(buf: bytes) -> GGUFHeader:
    """Parse a GGUF header from ``buf``. Raises ``_NeedMore`` if ``buf`` is too short."""
    r = _Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    r.scalar("I", 4)  # version
    n_tensors, n_kv = r.scalar("Q", 8), r.scalar("Q", 8)
    metadata = {}
    for _ in range(n_kv):
        key = r.string()
        metadata[key] = r.value(r.scalar("I", 4))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = tuple(r.scalar("Q", 8) for _ in range(r.scalar("I", 4)))
        tensors.append((name, dims, r.scalar("I", 4), r.scalar("Q", 8)))
    align = metadata.get("general.alignment", 32)
    return GGUFHeader(metadata, tensors, (r.pos + align - 1) // align * align)


def fetch_header(get_range: Callable[[int, int], bytes], start: int = 2 << 20, limit: int = 256 << 20) -> GGUFHeader:
    """Fetch just enough leading bytes to parse the header. ``get_range(a, b)`` returns bytes a..b inclusive."""
    buf = get_range(0, start - 1)
    while True:
        try:
            return parse_header(buf)
        except _NeedMore:
            if len(buf) >= limit:
                raise RuntimeError("GGUF header larger than limit")
            more = get_range(len(buf), 2 * len(buf) - 1)
            if not more:
                raise RuntimeError("truncated GGUF file")
            buf += more


def diff_metadata(old: GGUFHeader, new: GGUFHeader) -> dict[str, str]:
    """Return {key: 'added' | 'removed' | 'changed'} for metadata keys that differ."""
    out = {}
    for key in sorted(set(old.metadata) | set(new.metadata)):
        if key not in old.metadata:
            out[key] = "added"
        elif key not in new.metadata:
            out[key] = "removed"
        elif old.metadata[key] != new.metadata[key]:
            out[key] = "changed"
    return out


def same_tensor_layout(old: GGUFHeader, new: GGUFHeader) -> bool:
    """True if both files declare the same tensors with the same shapes and types."""
    return [t[:3] for t in old.tensors] == [t[:3] for t in new.tensors]
