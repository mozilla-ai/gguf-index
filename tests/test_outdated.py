"""Tests for GGUF header parsing and the outdated check (no network)."""

import struct
from unittest.mock import MagicMock

import pytest

from gguf_index.header import diff_metadata, fetch_header, parse_header, same_tensor_layout
from gguf_index.outdated import OUTDATED, REMOVED, UP_TO_DATE, check_entry
from gguf_index.storage import GGUFEntry


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(metadata: dict, tensors: list[tuple[str, tuple[int, ...], int, int]]) -> bytes:
    """Build a minimal GGUF v3 header with string/uint32 metadata."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += _s(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        else:
            out += struct.pack("<II", 4, value)
    for name, dims, ttype, offset in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ttype, offset)
    return out


TENSORS = [("blk.0.attn_q.weight", (64, 64), 12, 0), ("output.weight", (64, 100), 12, 4096)]


class TestHeader:
    def test_parse_roundtrip(self):
        buf = make_gguf({"general.architecture": "llama", "tokenizer.chat_template": "{{ x }}"}, TENSORS)
        h = parse_header(buf + b"\0" * 64)
        assert h.metadata["general.architecture"] == "llama"
        assert h.metadata["tokenizer.chat_template"] == "{{ x }}"
        assert [t[0] for t in h.tensors] == ["blk.0.attn_q.weight", "output.weight"]
        assert h.data_offset % 32 == 0 and h.data_offset >= len(buf)

    def test_fetch_header_grows_buffer(self):
        buf = make_gguf({"tokenizer.chat_template": "x" * 5000}, TENSORS) + b"\0" * 64
        calls = []

        def get_range(a, b):
            calls.append((a, b))
            return buf[a:b + 1]

        h = fetch_header(get_range, start=1024)
        assert h.metadata["tokenizer.chat_template"] == "x" * 5000
        assert len(calls) > 1

    def test_not_gguf(self):
        with pytest.raises(ValueError):
            parse_header(b"NOPE" + b"\0" * 64)

    def test_diff_and_layout(self):
        a = parse_header(make_gguf({"tokenizer.chat_template": "a", "general.name": "m"}, TENSORS) + b"\0" * 64)
        b = parse_header(make_gguf({"tokenizer.chat_template": "b", "general.license": "mit"}, TENSORS) + b"\0" * 64)
        assert diff_metadata(a, b) == {
            "general.license": "added",
            "general.name": "removed",
            "tokenizer.chat_template": "changed",
        }
        assert same_tensor_layout(a, b)
        c = parse_header(make_gguf({}, TENSORS[:1]) + b"\0" * 64)
        assert not same_tensor_layout(a, c)


def _entry(sha="old", rev="r1"):
    return GGUFEntry(sha256=sha, repo_id="org/model-GGUF", revision=rev, filename="model-Q4_K_M.gguf", size=1)


def _api(sha_by_rev: dict, commits: list[str]):
    api = MagicMock()

    def files_at(base_url, repo_id, revision, filenames):
        sha = sha_by_rev.get(revision)
        return [] if sha is None else [{"filename": filenames[0], "sha256": sha, "size": 1, "repo_id": repo_id, "revision": revision}]

    api._fetch_files_at_revision.side_effect = files_at
    api._fetch_file_commits.return_value = [{"id": c, "date": f"2026-01-0{i}", "title": c} for i, c in enumerate(commits, 1)]
    return api


class TestCheckEntry:
    def test_up_to_date(self):
        res = check_entry(_api({"main": "old"}, []), _entry())
        assert res.status == UP_TO_DATE

    def test_removed(self):
        res = check_entry(_api({}, []), _entry())
        assert res.status == REMOVED

    def test_outdated_skips_commits_that_did_not_touch_the_file(self):
        # newest first: r5 README, r4 new upload (v3), r3 README, r2 new upload (v2), r1 = local file (v1)
        shas = {"main": "v3", "r5": "v3", "r4": "v3", "r3": "v2", "r2": "v2", "r1": "old"}
        res = check_entry(_api(shas, ["r5", "r4", "r3", "r2", "r1"]), _entry())
        assert res.status == OUTDATED
        assert [c["id"] for c in res.newer_commits] == ["r4", "r2"]
