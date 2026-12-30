"""Shared validation for local dataset and document inputs."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


def validate_input_path(file_path: str | Path, *, label: str) -> Path:
    """Resolve and validate a local input path without echoing it to callers."""

    if isinstance(file_path, str) and not file_path.strip():
        raise ValueError(f"{label} path cannot be empty.")

    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found.")
    if not path.is_file():
        raise ValueError(
            f"The provided {label.lower()} path is not a file (not a regular file)."
        )
    return path


@contextmanager
def open_validated_file(
    file_path: str | Path,
    *,
    label: str,
    maximum_size_bytes: int,
) -> Iterator[tuple[Path, BinaryIO, int]]:
    """Open a regular file after checking its size using the opened descriptor."""

    path = validate_input_path(file_path, label=label)

    try:
        source = path.open("rb")
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} file not found.") from None
    except OSError:
        raise ValueError(f"Unable to access {label.lower()} file.") from None

    with source:
        try:
            file_stat = os.fstat(source.fileno())
        except OSError:
            raise ValueError(f"Unable to access {label.lower()} file.") from None

        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"Provided {label.lower()} path is not a regular file.")
        if file_stat.st_size > maximum_size_bytes:
            raise ValueError(f"{label} exceeds the maximum allowed file size.")

        yield path, source, file_stat.st_size
