"""Check whether an identified GGUF file is still the latest version in its repository.

Quantizers often fix GGUF files in place: a new upload under the same filename.
Given an index entry (repo, revision, filename, sha256), this module asks the Hub
for the file's current sha256 and its commit history, and optionally explains
what changed by reading only the GGUF headers of both versions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from .api import HuggingFaceAPI
from .header import GGUFHeader, diff_metadata, fetch_header, same_tensor_layout
from .storage import GGUFEntry

UP_TO_DATE = "up_to_date"
OUTDATED = "outdated"
REMOVED = "removed"


@dataclass
class OutdatedResult:
    entry: GGUFEntry
    status: str
    latest_sha256: str | None = None
    newer_commits: list[dict[str, Any]] = field(default_factory=list)
    diff: dict[str, Any] | None = None


def _commit_summary(c: dict[str, Any]) -> dict[str, Any]:
    return {"id": c.get("id"), "date": c.get("date"), "title": c.get("title", "")}


def _sha_at(api: HuggingFaceAPI, base_url: str, repo_id: str, revision: str, filename: str) -> str | None:
    found = api._fetch_files_at_revision(base_url, repo_id, revision, [filename])
    return found[0]["sha256"] if found else None


def check_entry(
    api: HuggingFaceAPI,
    entry: GGUFEntry,
    with_diff: bool = False,
    max_commits: int = 100,
) -> OutdatedResult:
    """Compare ``entry`` with the current version of the same file on the Hub.

    ``newer_commits`` lists only the commits where this file's content actually
    changed after ``entry.revision`` (README-only commits are skipped), newest first.
    """
    base_url = f"https://huggingface.co/api/models/{entry.repo_id}"
    latest_sha = _sha_at(api, base_url, entry.repo_id, "main", entry.filename)
    if latest_sha is None:
        return OutdatedResult(entry, REMOVED)
    if latest_sha == entry.sha256:
        return OutdatedResult(entry, UP_TO_DATE, latest_sha)

    # The commits endpoint cannot filter by path, so walk the repo history
    # newest -> oldest until the indexed revision and keep sha transitions.
    commits = api._fetch_file_commits(base_url, entry.filename) or []
    newer: list[dict[str, Any]] = []
    prev_sha = latest_sha
    pending = None
    for i, c in enumerate(commits):
        if c.get("id") == entry.revision or i >= max_commits:
            break
        sha = _sha_at(api, base_url, entry.repo_id, c["id"], entry.filename)
        if pending is not None and sha != prev_sha:
            newer.append(pending)
        pending, prev_sha = _commit_summary(c), sha
        if sha == entry.sha256:
            pending = None
            break
    if pending is not None:
        newer.append(pending)
    result = OutdatedResult(entry, OUTDATED, latest_sha, newer)
    if with_diff:
        result.diff = diff_revisions(api, entry.repo_id, entry.filename, entry.revision, "main")
    return result


def _range_getter(api: HuggingFaceAPI, url: str):
    client = api._get_http_client()

    def get_range(start: int, end: int) -> bytes:
        resp = client.get(url, headers={"Range": f"bytes={start}-{end}"}, follow_redirects=True)
        if resp.status_code == 416:
            return b""
        resp.raise_for_status()
        return resp.content

    return get_range


def _sample_tensor_data(get_range, header: GGUFHeader, samples: int = 16, nbytes: int = 32768) -> list[str]:
    """Hash small slices of tensor data spread over the file (offsets relative to the data section)."""
    tensors = sorted(header.tensors, key=lambda t: t[3])
    quantized = [t for t in tensors if t[2] not in (0, 1)]  # prefer non F32/F16 tensors
    pool = quantized if len(quantized) >= samples else tensors
    if not pool:
        return []
    picks = [pool[round(i * (len(pool) - 1) / max(samples - 1, 1))] for i in range(min(samples, len(pool)))]
    out = []
    for _, _, _, offset in picks:
        start = header.data_offset + offset
        out.append(hashlib.sha256(get_range(start, start + nbytes - 1)).hexdigest())
    return out


def diff_revisions(api: HuggingFaceAPI, repo_id: str, filename: str, old_rev: str, new_rev: str) -> dict[str, Any]:
    """Explain the difference between two revisions of a GGUF file using headers only.

    Returns changed metadata keys and a verdict on tensor data:
    ``metadata_only`` (same layout, sampled tensor bytes identical),
    ``weights_changed`` (same layout, sampled bytes differ) or
    ``requantized`` (tensor names, shapes or types differ).
    Split files are read from the given filename only (normally shard 1).
    """
    url = "https://huggingface.co/{repo}/resolve/{rev}/{file}"
    old_get = _range_getter(api, url.format(repo=repo_id, rev=old_rev, file=filename))
    new_get = _range_getter(api, url.format(repo=repo_id, rev=new_rev, file=filename))
    old_h, new_h = fetch_header(old_get), fetch_header(new_get)
    if not same_tensor_layout(old_h, new_h):
        tensors = "requantized"
    elif _sample_tensor_data(old_get, old_h) == _sample_tensor_data(new_get, new_h):
        tensors = "metadata_only"
    else:
        tensors = "weights_changed"
    return {"metadata_changed": diff_metadata(old_h, new_h), "tensors": tensors}
