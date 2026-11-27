"""Seekable HTTP file over Range requests and remote ZIP access (central directory without download).

``HttpRangeFile`` downloads only the byte ranges that are read, in blocks of ``block_size`` bytes kept
in an LRU cache. ``open_remote_zip(url)`` wraps it in a :class:`zipfile.ZipFile`, so listing a 10 GB
archive costs a few MB of traffic and members can be streamed one by one (sequentially, in
``header_offset`` order, see :func:`members_in_offset_order`).

Hugging Face: ``/resolve/`` URLs redirect (302) to a pre-signed CDN URL. We follow redirects on HEAD,
use the final URL for Range GETs and re-resolve once if the CDN answers 401/403 (expired signature).
``HF_TOKEN`` (env) is sent as ``Authorization: Bearer`` to huggingface.co only (requests drops it on
cross-host redirects).
"""

from __future__ import annotations

import io
import logging
import os
import random
import threading
import time
import zipfile
from collections import OrderedDict
from typing import Any, Callable
from urllib.parse import urlparse

import requests

from dmgcd.errors import RemoteIOError

__all__ = ["HttpRangeFile", "RemoteZipFile", "open_remote_zip", "members_in_offset_order", "DEFAULT_BLOCK_SIZE"]

log = logging.getLogger(__name__)

DEFAULT_BLOCK_SIZE = 4 * 1024 * 1024
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_RETRY_EXC: tuple[type[BaseException], ...] = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


class _RetryableHTTP(Exception):
    def __init__(self, status: int | None, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _retry_after_seconds(resp: requests.Response) -> float | None:
    val = resp.headers.get("Retry-After")
    if val is None:
        return None
    try:
        return max(0.0, min(60.0, float(val)))
    except ValueError:
        return None


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file-like object backed by HTTP Range requests.

    Args:
        url: http(s) URL of the resource.
        block_size: download granularity in bytes (default 4 MiB).
        cache_mb: LRU block cache limit in MiB (default 256; at least one block is kept).
        timeout: ``(connect, read)`` timeout in seconds for every request.
        max_retries: retries for timeouts, connection errors, 429 and 5xx (default 6).
        backoff_base: first backoff delay in seconds; doubles per retry, plus uniform jitter
            ``[0, backoff_base)``; ``Retry-After`` (capped at 60 s) overrides it for 429/503.
        token: bearer token; defaults to env ``HF_TOKEN`` for huggingface.co hosts.
        session: optional ``requests.Session`` (e.g. with ``trust_env=False`` in tests).

    Raises:
        RemoteIOError: HEAD fails after retries, ``Content-Length`` missing, server returns 200 to
            a Range request (it ignores Range), short/oversized bodies after retries, or 4xx.

    Attributes:
        size: total size in bytes.
        url: original URL; ``resolved_url``: final URL after redirects.
        bytes_downloaded / requests_made: transfer statistics.
    """

    def __init__(
        self,
        url: str,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        cache_mb: int = 256,
        timeout: tuple[float, float] = (15.0, 60.0),
        max_retries: int = 6,
        backoff_base: float = 0.5,
        token: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__()
        if block_size < 1024:
            raise ValueError(f"block_size must be >= 1024 bytes, got {block_size}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self.url = url
        self.block_size = int(block_size)
        self.max_blocks = max(1, (int(cache_mb) * 1024 * 1024) // self.block_size)
        self.timeout = timeout
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self._own_session = session is None
        self._session = session if session is not None else requests.Session()
        host = urlparse(url).hostname or ""
        tok = token if token is not None else (os.environ.get("HF_TOKEN") if host.endswith("huggingface.co") else None)
        self._headers: dict[str, str] = {"Accept-Encoding": "identity"}
        if tok:
            self._headers["Authorization"] = f"Bearer {tok}"
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self._pos = 0
        self.bytes_downloaded = 0
        self.requests_made = 0
        self.resolved_url = url
        self.size = self._resolve()

    # ------------------------------------------------------------------ HTTP
    def _with_retry(self, what: str, op: Callable[[], Any]) -> Any:
        last: str = ""
        for attempt in range(self.max_retries + 1):
            try:
                return op()
            except _RetryableHTTP as exc:
                last = f"HTTP {exc.status}: {exc}"
                delay = exc.retry_after
            except _RETRY_EXC as exc:
                last = f"{type(exc).__name__}: {exc}"
                delay = None
            if attempt == self.max_retries:
                break
            if delay is None:
                delay = self.backoff_base * (2**attempt) + random.uniform(0.0, self.backoff_base)
            log.warning("%s %s failed (%s); retry %d/%d in %.2fs", what, self.url, last, attempt + 1, self.max_retries, delay)
            time.sleep(delay)
        raise RemoteIOError(
            f"{what} {self.url} failed after {self.max_retries + 1} attempts: {last}",
            context={"url": self.url, "what": what, "last_error": last},
        )

    def _head_once(self) -> int:
        self.requests_made += 1
        resp = self._session.head(self.url, headers=self._headers, allow_redirects=True, timeout=self.timeout)
        try:
            if resp.status_code in _RETRY_STATUS:
                raise _RetryableHTTP(resp.status_code, "HEAD", _retry_after_seconds(resp))
            if resp.status_code >= 400:
                raise RemoteIOError(
                    f"HEAD {self.url} -> HTTP {resp.status_code}",
                    context={"url": self.url, "status": resp.status_code},
                )
            length = resp.headers.get("Content-Length")
            if length is None or not length.isdigit():
                raise RemoteIOError(
                    f"HEAD {self.url}: missing/invalid Content-Length ({length!r}); cannot seek",
                    context={"url": self.url, "content_length": length},
                )
            self.resolved_url = resp.url
            return int(length)
        finally:
            resp.close()

    def _resolve(self) -> int:
        return int(self._with_retry("HEAD", self._head_once))

    def _get_range_once(self, start: int, end: int) -> bytes:
        self.requests_made += 1
        headers = dict(self._headers)
        headers["Range"] = f"bytes={start}-{end}"
        target = self.resolved_url
        if urlparse(target).hostname != urlparse(self.url).hostname:
            headers.pop("Authorization", None)
        resp = self._session.get(target, headers=headers, timeout=self.timeout, stream=True, allow_redirects=True)
        try:
            status = resp.status_code
            if status in _RETRY_STATUS:
                raise _RetryableHTTP(status, f"GET range {start}-{end}", _retry_after_seconds(resp))
            if status in (401, 403) and target != self.url:
                log.info("signed URL rejected (%d); re-resolving %s", status, self.url)
                self._head_once()
                raise _RetryableHTTP(status, "expired signed URL")
            if status == 200:
                raise RemoteIOError(
                    f"server ignores Range (HTTP 200 for bytes={start}-{end}) at {target}",
                    context={"url": self.url, "range": [start, end], "status": 200},
                )
            if status != 206:
                raise RemoteIOError(
                    f"GET {target} bytes={start}-{end} -> HTTP {status}, expected 206",
                    context={"url": self.url, "range": [start, end], "status": status},
                )
            data = resp.content
        finally:
            resp.close()
        expected = end - start + 1
        if len(data) != expected:
            raise _RetryableHTTP(206, f"short/oversized body: got {len(data)} bytes, expected {expected}")
        self.bytes_downloaded += len(data)
        return data

    def _block(self, idx: int) -> bytes:
        with self._lock:
            blk = self._cache.get(idx)
            if blk is not None:
                self._cache.move_to_end(idx)
                return blk
        start = idx * self.block_size
        end = min(self.size, start + self.block_size) - 1
        data = self._with_retry("GET", lambda: self._get_range_once(start, end))
        with self._lock:
            self._cache[idx] = data
            self._cache.move_to_end(idx)
            while len(self._cache) > self.max_blocks:
                self._cache.popitem(last=False)
        return data

    # ------------------------------------------------------------- io API
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        self._check_closed()
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the position; seeking past EOF is allowed (reads then return b"")."""
        self._check_closed()
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self._pos + offset
        elif whence == io.SEEK_END:
            new = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if new < 0:
            raise ValueError(f"negative seek position {new}")
        self._pos = new
        return new

    def readinto(self, b: Any) -> int:
        """Fill buffer ``b`` from the current position; returns bytes read (0 at EOF)."""
        self._check_closed()
        view = memoryview(b).cast("B")
        want = min(len(view), max(0, self.size - self._pos))
        done = 0
        while done < want:
            idx, off = divmod(self._pos + done, self.block_size)
            blk = self._block(idx)
            n = min(want - done, len(blk) - off)
            view[done : done + n] = blk[off : off + n]
            done += n
        self._pos += done
        return done

    def readall(self) -> bytes:
        """Read from the current position to EOF."""
        out = bytearray(max(0, self.size - self._pos))
        n = self.readinto(out)
        return bytes(out[:n])

    def _check_closed(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on closed HttpRangeFile")

    def close(self) -> None:
        """Drop the cache and close the owned session."""
        if not self.closed:
            self._cache.clear()
            if self._own_session:
                self._session.close()
        super().close()


class RemoteZipFile(zipfile.ZipFile):
    """``ZipFile`` over an :class:`HttpRangeFile`; closing it also closes the HTTP file."""

    def __init__(self, http_file: HttpRangeFile) -> None:
        self.http = http_file
        super().__init__(http_file, mode="r")

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.http.close()


def open_remote_zip(url: str, **http_kwargs: Any) -> zipfile.ZipFile:
    """Open a remote ZIP archive reading only what is needed (central directory first).

    Args:
        url: http(s) URL of the archive.
        **http_kwargs: forwarded to :class:`HttpRangeFile` (``block_size``, ``cache_mb``, ``session``...).

    Returns:
        A :class:`RemoteZipFile` (subclass of ``zipfile.ZipFile``); ``.http`` exposes transfer stats.

    Raises:
        RemoteIOError: HTTP failures (see :class:`HttpRangeFile`).
        DataIntegrityError: the resource is not a valid ZIP archive.
    """
    from dmgcd.errors import DataIntegrityError

    f = HttpRangeFile(url, **http_kwargs)
    try:
        return RemoteZipFile(f)
    except zipfile.BadZipFile as exc:
        f.close()
        raise DataIntegrityError(f"not a valid ZIP archive: {url}: {exc}", context={"url": url}) from exc
    except BaseException:
        f.close()
        raise


def members_in_offset_order(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Return archive members sorted by ``header_offset`` (sequential reading = minimal seeking)."""
    return sorted(zf.infolist(), key=lambda zi: zi.header_offset)
