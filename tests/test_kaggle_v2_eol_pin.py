"""Frozen-protocol pin between K02 and later stages tolerates only line-ending differences (K03 run 74a5673c)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "kaggle" / "v2"))
from stage_lib import eol_variant_sha256  # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_crlf_and_lf_forms_of_the_same_text_match(tmp_path: Path) -> None:
    lf = b'{\n "a": 1\n}\n'
    f = tmp_path / "prereg.json"
    f.write_bytes(lf)
    ok = eol_variant_sha256(f, _sha(lf))
    assert _sha(lf) in ok and _sha(lf.replace(b"\n", b"\r\n")) in ok


def test_any_content_change_still_differs(tmp_path: Path) -> None:
    f = tmp_path / "prereg.json"
    f.write_bytes(b'{\n "a": 1\n}\n')
    ok = eol_variant_sha256(f, _sha(f.read_bytes()))
    for other in (b'{\n "a": 2\n}\n', b'{\r\n "a": 2\r\n}\r\n', b'{\n "a": 1\n}'):
        assert _sha(other) not in ok


def test_binary_file_matches_only_itself(tmp_path: Path) -> None:
    raw = b"\x00\x01\r\n\x02"
    f = tmp_path / "w.bin"
    f.write_bytes(raw)
    assert eol_variant_sha256(f, _sha(raw)) == {_sha(raw)}
