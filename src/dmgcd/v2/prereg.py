"""Pre-registration of the fold draw (P02-3): owner approval and integrity checks before any draw.

``configs/v2/fold_assignment_prereg.json`` holds the algorithm (code sha256), seed, rule, admissibility criteria,
grouping unit, dataset version and re-draw rules. The owner approves it together with the protocol amendments A1–A3
(``tools/research_v2/approve_prereg.py``), which records ``approval.core_sha256`` (sha256 of the canonical JSON of
everything except ``approval`` and ``status``) and ``approval.amendments_sha256``. :func:`check_approved` is called by
the freeze tool: any edit of the rule, the seed, the fold code or the amendments after approval blocks the draw.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from dmgcd.errors import DataIntegrityError
from dmgcd.folds_v2 import FoldRule
from dmgcd.io_utils import sha256_file
from dmgcd.platform_utils import project_root

__all__ = ["PREREG_PATH", "core_sha256", "load_prereg", "check_approved", "rule_from_prereg"]

PREREG_PATH = Path("configs") / "v2" / "fold_assignment_prereg.json"


def core_sha256(doc: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the pre-registration without ``status``, ``approval`` and ``approval_history``
    (approval bookkeeping is not part of the registered content; a re-approval appends to the history)."""
    core = {k: v for k, v in doc.items() if k not in ("status", "approval", "approval_history")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def load_prereg(path: Path | None = None) -> dict[str, Any]:
    """Read the pre-registration (default: the repository copy)."""
    p = Path(path) if path else project_root() / PREREG_PATH
    if not p.is_file():
        raise DataIntegrityError(f"fold pre-registration not found: {p}", context={"path": str(p)})
    return json.loads(p.read_text(encoding="utf-8"))


def rule_from_prereg(doc: dict[str, Any]) -> FoldRule:
    """The registered :class:`FoldRule` (lists converted to tuples); the seed must equal the registered seed."""
    r = dict(doc["rule"])
    if int(r["seed"]) != int(doc["seed"]):
        raise DataIntegrityError(f"rule seed {r['seed']} != registered seed {doc['seed']}", context={})
    r["large_events"] = tuple(r["large_events"])
    r["excluded_from_eval"] = tuple(r.get("excluded_from_eval", ()))
    rule = FoldRule(**r)
    rule.check()
    return rule


def check_approved(doc: dict[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    """Verify owner approval and that nothing changed since; returns a record for the folds document.

    Raises:
        DataIntegrityError: not approved, core / code / amendments sha256 differs from the approved values.
    """
    base = Path(root) if root else project_root()
    if doc.get("status") != "APPROVED":
        raise DataIntegrityError(f"fold pre-registration status is {doc.get('status')!r}: the owner must approve the rule and the "
                                 "amendments A1-A3 (tools/research_v2/approve_prereg.py) before the draw", context={})
    ap = doc.get("approval") or {}
    if not ap.get("approved_by") or not ap.get("approved_at"):
        raise DataIntegrityError("approval lacks approved_by / approved_at", context={})
    core = core_sha256(doc)
    if core != ap.get("core_sha256"):
        raise DataIntegrityError(f"pre-registration changed after approval (core sha256 {core[:12]}... != approved "
                                 f"{str(ap.get('core_sha256'))[:12]}...)", context={})
    code = sha256_file(base / doc["algorithm"]["module"])
    if code != doc["algorithm"]["code_sha256"]:
        raise DataIntegrityError(f"{doc['algorithm']['module']} changed since registration (sha256 {code[:12]}...)", context={})
    amend = base / doc["amendments_document"]
    if not amend.is_file():
        raise DataIntegrityError(f"amendments document not found: {amend}", context={"path": str(amend)})
    asha = sha256_file(amend)
    if asha != ap.get("amendments_sha256"):
        raise DataIntegrityError(f"{doc['amendments_document']} changed after approval (sha256 {asha[:12]}...)", context={})
    return {"core_sha256": core, "code_sha256": code, "amendments_sha256": asha, "approved_by": ap["approved_by"],
            "approved_at": ap["approved_at"]}
