"""HttpRangeFile / open_remote_zip against a local Range-capable HTTP server (no internet needed)."""

from __future__ import annotations

import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
import requests

from dmgcd.data.bright_preflight import BrightExpectations, compare_with_expectations, parse_member_names, summarize_events
from dmgcd.errors import DataIntegrityError, RemoteIOError
from dmgcd.remote_zip import HttpRangeFile, members_in_offset_order, open_remote_zip


class _State:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.fail_next_gets = 0
        self.ignore_range = False
        self.gets = 0


def _handler(state: _State) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:  # keep pytest output clean
            return

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(state.payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            state.gets += 1
            if state.fail_next_gets > 0:
                state.fail_next_gets -= 1
                body = b"unavailable"
                self.send_response(503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            rng = self.headers.get("Range")
            m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng or "")
            if state.ignore_range or m is None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(state.payload)))
                self.end_headers()
                self.wfile.write(state.payload)
                return
            start, end = int(m.group(1)), min(int(m.group(2)), len(state.payload) - 1)
            body = state.payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(state.payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _make_zip() -> tuple[bytes, dict[str, bytes]]:
    rng = np.random.default_rng(0)
    members = {
        "pre-event/bata-explosion_00000001_pre_disaster.tif": rng.integers(0, 255, 300_000, dtype=np.uint8).tobytes(),
        "pre-event/bata-explosion_00000002_pre_disaster.tif": bytes(200_000),
        "pre-event/la_palma-volcano_00000007_pre_disaster.tif": rng.integers(0, 4, 150_000, dtype=np.uint8).tobytes(),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pre-event/", b"")
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue(), members


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        # The client legitimately aborts the 200-without-Range response mid-stream; other errors surface.
        import sys

        exc = sys.exc_info()[1]
        if not isinstance(exc, (ConnectionError, BrokenPipeError)):
            super().handle_error(request, client_address)  # type: ignore[arg-type]


@pytest.fixture
def server() -> Iterator[tuple[str, _State, dict[str, bytes]]]:
    payload, members = _make_zip()
    state = _State(payload)
    httpd = _QuietServer(("127.0.0.1", 0), _handler(state))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/pre-event.zip", state, members
    finally:
        httpd.shutdown()
        httpd.server_close()


def _session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # never route localhost through a corporate proxy
    return s


def test_member_bytes_identical(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, members = server
    with open_remote_zip(url, block_size=64 * 1024, cache_mb=1, session=_session(), backoff_base=0.01) as zf:
        assert zf.testzip() is None  # CRC of every member verified by zipfile
        for name, data in members.items():
            assert zf.read(name) == data
        order = [zi.filename for zi in members_in_offset_order(zf)]
        offsets = [zi.header_offset for zi in members_in_offset_order(zf)]
        assert offsets == sorted(offsets) and order[0] == "pre-event/"
        http = zf.http  # type: ignore[attr-defined]
        assert http.bytes_downloaded > 0 and http.requests_made >= 2


def test_seek_and_partial_reads(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, _ = server
    f = HttpRangeFile(url, block_size=4096, cache_mb=1, session=_session())
    try:
        assert f.size == len(state.payload)
        f.seek(5000)
        assert f.read(10_000) == state.payload[5000:15000]
        f.seek(-100, io.SEEK_END)
        assert f.read() == state.payload[-100:]
        assert f.read(10) == b""
        assert f.max_blocks == 256
    finally:
        f.close()
    with pytest.raises(ValueError):
        f.read(1)


def test_retry_on_503(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, members = server
    state.fail_next_gets = 2
    with open_remote_zip(url, block_size=64 * 1024, session=_session(), backoff_base=0.01) as zf:
        name = next(iter(members))
        assert zf.read(name) == members[name]
    assert state.gets >= 3


def test_retry_exhausted(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, _ = server
    state.fail_next_gets = 100
    f = HttpRangeFile(url, session=_session(), backoff_base=0.001, max_retries=2)
    with pytest.raises(RemoteIOError, match="after 3 attempts") as ei:
        f.read(10)
    assert ei.value.exit_code == 9
    f.close()


def test_server_ignoring_range(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, _ = server
    state.ignore_range = True
    with pytest.raises(RemoteIOError, match="ignores Range"):
        open_remote_zip(url, session=_session(), backoff_base=0.01)


def test_not_a_zip(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, state, _ = server
    state.payload = b"definitely not a zip archive" * 100
    with pytest.raises(DataIntegrityError):
        open_remote_zip(url, session=_session(), backoff_base=0.01)


def test_preflight_analysis_offline(server: tuple[str, _State, dict[str, bytes]]) -> None:
    url, _, _ = server
    with open_remote_zip(url, block_size=64 * 1024, session=_session()) as zf:
        recs, fails = parse_member_names("pre", zf.infolist())
    assert fails == [] and len(recs) == 3
    _, fails = parse_member_names("post", [zipfile.ZipInfo("bata-explosion_00000001_pre_disaster.tif")])
    assert fails and "kind" in fails[0]
    _, fails = parse_member_names("pre", [zipfile.ZipInfo("Bata_1_pre.tif")])
    assert fails and "regex" in fails[0]
    events = summarize_events(recs)
    assert events["bata-explosion"]["n_pre"] == 2
    assert events["bata-explosion"]["n_triplets"] == 0  # no post/target in this archive
    assert events["bata-explosion"]["median_pre_compression_ratio"] > 1.0
    exp = BrightExpectations(repo_id="x", n_events=2, n_triplets=0, events=["bata-explosion", "la_palma-volcano"])
    mismatches, warnings = compare_with_expectations(events, exp)
    assert mismatches == []
    assert any("incomplete" in w for w in warnings)
    exp2 = BrightExpectations(repo_id="x", n_events=14, n_triplets=4246, events=["bata-explosion"])
    mismatches, _ = compare_with_expectations(events, exp2)
    assert any("n_triplets" in m for m in mismatches) and any("unexpected" in m for m in mismatches)


def test_expectations_file_is_consistent(repo_root: Path) -> None:
    from dmgcd.config import load_yaml_config

    exp = load_yaml_config(repo_root / "configs" / "bright_expectations.yaml", BrightExpectations)
    assert len(exp.events) == exp.n_events == 14
    assert sum(exp.per_event_triplets.values()) == exp.n_triplets == 4246
    assert set(exp.per_event_triplets) == set(exp.events)
