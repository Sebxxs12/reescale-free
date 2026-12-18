"""HTTPS file downloader adapter with strict TLS verification."""

from __future__ import annotations

import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

CHUNK_BYTES = 256 * 1024
DEFAULT_TIMEOUT_S = 120.0


class DownloadError(RuntimeError):
    """Raised when a remote file cannot be downloaded safely."""


class UrllibFileDownloader:
    """Streams an HTTPS URL to disk using Python's default verified TLS context."""

    def __init__(self, *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self._timeout = timeout

    def download(
        self,
        url: str,
        destination: Path,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        if not url.startswith("https://"):
            raise DownloadError(f"refusing non-HTTPS download URL: {url}")
        context = ssl.create_default_context()
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "reescale-free/0.1 (+https://github.com/Sebxxs12/reescale-free)"
            },
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(
                request, timeout=self._timeout, context=context
            ) as response:
                total_header = response.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                downloaded = 0
                with destination.open("wb") as out:
                    while True:
                        chunk = response.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress is not None:
                            progress(downloaded, total_bytes)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            destination.unlink(missing_ok=True)
            raise DownloadError(f"download failed: {exc}") from exc
