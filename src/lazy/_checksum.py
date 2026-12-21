# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Shared SHA-256 verification for cached dataset files."""

from __future__ import annotations

import hashlib
import io
import os
import pathlib
import time

CHECKED: set[tuple[int, ...]] = set()
"""The files whose checksum this process has confirmed, by device, inode, size,
and modification and change times.
"""

SETTLED_NS = 2_000_000_000
"""How long ago, in nanoseconds, a file must have last changed for its
confirmed checksum to be remembered. A file system stamps times from a clock
that ticks every few milliseconds, or every 2 s on FAT, so a rewrite within
one tick of the last change keeps every time. A rewrite after a file has been
unchanged for longer than one tick gets a later change time.
"""


def identity(stat: os.stat_result) -> tuple[int, ...]:
    """A file's device, inode, size, and modification and change times.

    Args:
        stat: The file's status, from ``os.fstat``.

    Returns:
        The five numbers; the times in nanoseconds.
    """
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def verify_stream(
    stream: io.BufferedReader,
    expected: str,
    filename: str,
    *,
    checked: set[tuple[int, ...]] | None = None,
    settled_ns: int | None = None,
) -> None:
    """Raises unless the open file holds the expected SHA-256 bytes.

    Hashing reads the whole file, so each process hashes a file once, and
    again whenever it is replaced or rewritten: a rename gives it a new
    inode, and a write changes its change time, which no user can set. A
    file that changed less than :data:`SETTLED_NS` ago is not remembered,
    since a rewrite within the same tick of the file system's clock would
    keep its times; it is hashed again at its next check.

    Args:
        stream: The file, open for reading in binary mode.
        expected: Expected lowercase hex SHA-256 digest.
        filename: Published name of the file, used in error messages.
        checked: Optional cache set to consult and update instead of
            :data:`CHECKED`.
        settled_ns: Optional settlement window in nanoseconds instead of
            :data:`SETTLED_NS`.

    Raises:
        OSError: If the file's SHA-256 does not match ``expected``.
    """
    cache = CHECKED if checked is None else checked
    window = SETTLED_NS if settled_ns is None else settled_ns
    key = identity(os.fstat(stream.fileno()))
    if key in cache:
        return
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise OSError(
            f"{stream.name} is not the published {filename}: its checksum"
            f" differs (expected SHA-256 {expected}, got {actual}). Delete"
            f" {stream.name} and load it again to download it."
        )
    # A file written while it was hashed has new times: what was hashed
    # may not be what the key names.
    after = os.fstat(stream.fileno())
    settled = time.time_ns() - after.st_ctime_ns >= window
    if settled and identity(after) == key:
        cache.add(key)


def verify_path(
    path: pathlib.Path,
    expected: str,
    filename: str,
    *,
    checked: set[tuple[int, ...]] | None = None,
    settled_ns: int | None = None,
) -> None:
    """Verifies that ``path`` matches ``expected`` SHA-256, caching hits.

    Args:
        path: Path to the local file to verify.
        expected: Expected lowercase hex SHA-256 digest.
        filename: Published name of the file, used in error messages.
        checked: Optional cache set to consult and update instead of
            :data:`CHECKED`.
        settled_ns: Optional settlement window in nanoseconds instead of
            :data:`SETTLED_NS`.

    Raises:
        OSError: If the file's SHA-256 does not match ``expected``.
    """
    with path.open("rb") as stream:
        verify_stream(
            stream,
            expected,
            filename,
            checked=checked,
            settled_ns=settled_ns,
        )
