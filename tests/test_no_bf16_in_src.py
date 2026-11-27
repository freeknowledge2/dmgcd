"""Static guards: no bfloat16 in src/ (except precision.py, env_audit.py); no autocast without dtype=."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "dmgcd"
BF16_ALLOWED = {"precision.py", "env_audit.py"}


def _py_files() -> list[Path]:
    files = sorted(SRC.rglob("*.py"))
    assert files, f"no sources found under {SRC}"
    return files


def test_no_bfloat16_outside_allowed() -> None:
    hits = []
    for f in _py_files():
        if f.name in BF16_ALLOWED and f.parent == SRC:
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if "bfloat16" in line:
                hits.append(f"{f.relative_to(SRC.parent)}:{i}: {line.strip()}")
    assert not hits, "bfloat16 is forbidden in src/:\n" + "\n".join(hits)


def _is_autocast(node: ast.Call) -> bool:
    fn = node.func
    return (isinstance(fn, ast.Attribute) and fn.attr == "autocast") or (isinstance(fn, ast.Name) and fn.id == "autocast")


def test_autocast_always_has_dtype() -> None:
    hits = []
    for f in _py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_autocast(node):
                if not any(kw.arg == "dtype" for kw in node.keywords):
                    hits.append(f"{f.relative_to(SRC.parent)}:{node.lineno}")
    assert not hits, "torch.autocast( without dtype= at:\n" + "\n".join(hits)


def test_guard_detects_violation(tmp_path: Path) -> None:
    code = "import torch\nwith torch.autocast('cuda'):\n    pass\n"
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _is_autocast(n)]
    assert calls and not any(kw.arg == "dtype" for kw in calls[0].keywords)
