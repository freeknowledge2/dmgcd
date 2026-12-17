"""Record the owner's approval of the fold pre-registration and of the protocol amendments A1–A4 (P02-3).

Run by the project owner only, after reading ``configs/v2/fold_assignment_prereg.json`` and
``docs/research_v2/PROTOCOL_AMENDMENTS_A1_A3.md``; then commit both files and upload the code to Kaggle again.

``python tools/research_v2/approve_prereg.py --approver "<name>" [--prereg configs/v2/fold_assignment_prereg.json]``

Approval stores the sha256 of the rule (everything except status/approval) and of the amendments file, so any later
edit blocks the draw until approved again. Refuses to re-approve an already approved file unless ``--reapprove`` and
``--reason`` are given (the reason is appended to ``approval_history``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_text, sha256_file
from dmgcd.platform_utils import project_root
from dmgcd.v2.prereg import PREREG_PATH, core_sha256, load_prereg, rule_from_prereg


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--approver", required=True)
    ap.add_argument("--prereg", type=Path, default=project_root() / PREREG_PATH)
    ap.add_argument("--reapprove", action="store_true")
    ap.add_argument("--reason", default="")
    ap.add_argument("--out", type=Path, default=Path("approve_prereg_out"), help="directory of report.json")
    return ap.parse_args(argv)


@cli_entry("out", command="approve_prereg")
def main(argv: list[str] | None = None) -> CliResult:
    """Validate the rule and write the approval block."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    doc = load_prereg(a.prereg)
    rule_from_prereg(doc)  # the registered rule must be valid before it can be approved
    if doc.get("status") == "APPROVED" and not (a.reapprove and a.reason):
        raise DataIntegrityError("pre-registration is already approved; use --reapprove --reason '<why>'", context={})
    root = a.prereg.resolve().parents[2]
    amend = root / doc["amendments_document"]
    if not amend.is_file():
        raise DataIntegrityError(f"amendments document not found: {amend}", context={"path": str(amend)})
    hist = list(doc.get("approval_history", []))
    if doc.get("status") == "APPROVED":
        hist.append({**doc["approval"], "superseded_reason": a.reason})
    doc["approval"] = {"approved_by": a.approver, "approved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                       "core_sha256": core_sha256(doc), "amendments_sha256": sha256_file(amend)}
    if hist:
        doc["approval_history"] = hist
    doc["status"] = "APPROVED"
    atomic_write_text(a.prereg, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return CliResult(status="APPROVED", details=doc["approval"],
                     summary=[f"approved by {a.approver}; core sha256 {doc['approval']['core_sha256'][:16]}..., commit "
                              f"{a.prereg.name} and {amend.name} before the draw"])


if __name__ == "__main__":
    raise SystemExit(main())
