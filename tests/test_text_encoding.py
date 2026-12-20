"""Every tracked text file is UTF-8 without BOM and free of mojibake (UTF-8 read as cp1250/cp1252 and saved again)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".md", ".py", ".yaml", ".yml", ".json", ".csv", ".txt", ".ps1", ".toml", ".ipynb", ".cfg", ".ini"}
TEXT_NAMES = {".gitignore", ".gitattributes"}
# Built from code points so this file does not contain the markers itself.
MOJIBAKE = tuple(
    "".join(map(chr, cps))
    for cps in (
        (0xE2, 0x20AC),                           # lead of en/em dash and quotes read as cp1252
        (0x0139,), (0x0102,), (0x00C2,),          # cp1250 / cp1252 lead bytes
        (0x252C,), (0xD4, 0xF6),                  # cp852 console
        (0xFFFD,),                                # replacement character
    )
)
# Lead bytes alone are too broad (U+00C4 is a real letter); match them only with a typical continuation character.
LEADS = {chr(0xC3), chr(0xC5), chr(0xC4)}
CONT = set(map(chr, range(0x80, 0xC0))) | {chr(0x0102), chr(0x0139)} | set("€‚ƒ„…†‡ˆ‰Š‹Œ"
                                              "Ž‘’“”•–—˜™š›"
                                              "œžŸˇ˘ŁĄŞŻłąş"
                                              "ĽľżŔĆČĘĚĎĐ"
                                              "ŃŇŐŘŮŰŢŕăĺćč"
                                              "ęěďđńňőřůűţ˙")


def _tracked_text_files() -> list[Path]:
    git = shutil.which("git")
    if git is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run([git, "ls-files", "-z"], cwd=REPO, capture_output=True, check=True).stdout
    names = [n for n in out.decode("utf-8").split("\0") if n]
    return [REPO / n for n in names
            if (Path(n).suffix.lower() in TEXT_SUFFIXES or Path(n).name in TEXT_NAMES) and (REPO / n).is_file()]


def _markers(text: str) -> list[str]:
    hits = [m for m in MOJIBAKE if m in text]
    hits += [text[i:i + 2] for i in range(len(text) - 1) if text[i] in LEADS and text[i + 1] in CONT]
    return hits


def test_tracked_text_files_are_clean_utf8() -> None:
    files = _tracked_text_files()
    assert files, "no tracked text files found"
    bad: dict[str, str] = {}
    for path in files:
        raw = path.read_bytes()
        rel = path.relative_to(REPO).as_posix()
        if raw.startswith(b"\xef\xbb\xbf"):
            bad[rel] = "UTF-8 BOM"
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            bad[rel] = f"invalid UTF-8: {exc}"
            continue
        hits = _markers(text)
        if hits:
            bad[rel] = f"mojibake {sorted(set(hits))[:5]!r} ({len(hits)}x)"
    assert not bad, bad


def test_marker_detection_catches_typical_mojibake() -> None:
    good = "Zażółć gęślą jaźń — ±0,02 ≥ Δ → Ä"
    broken = good.encode("utf-8").decode("cp1252", errors="replace")
    assert _markers(good) == []
    assert _markers(broken)
    cp1250 = good.encode("utf-8").decode("cp1250", errors="replace")
    assert _markers(cp1250)
