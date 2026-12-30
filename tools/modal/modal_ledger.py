"""Fail-closed USD ledger for DMGCD 2.0 campaign I on Modal (amendment A5, owner limit 30 USD).

The ledger file (``modal_spend.json``, kept locally next to the stage reports, never on Modal) holds one entry per
remote call. Lifecycle of an entry:

1. ``reserve`` before the call: the worst case ``timeout x full hourly rate (GPU + CPU + RAM) x RESERVE_MARGIN`` is
   booked. The call is refused (:class:`SpendBudgetError`, exit 5) when spent + open reservations + this reservation
   would exceed ``WORKING_CAP_USD``. An open reservation counts at its full value until it is settled, so a crashed
   client never frees money it may have spent.
2. ``settle`` after the call returns or fails: the cost is ``client wall seconds x full rate`` (client wall includes
   queueing and container start, so it is an upper bound of the billed time). An entry is settled once.
3. ``reconcile`` (optional, later): the owner copies the cost the Modal dashboard shows for that app; the entry's cost
   becomes the larger of the two figures. A reconciliation can raise the cost, never lower it.

Rates are the public Modal prices of 2026-12-30 (per second). They are constants on purpose: a price change requires a
code change and a commit, so the ledger of a campaign is computed with one price list.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmgcd.errors import DiskBudgetError  # noqa: E402
from dmgcd.io_utils import atomic_write_text  # noqa: E402

__all__ = ["SCHEMA", "GPU_USD_PER_S", "CPU_CORE_USD_PER_S", "MEM_GIB_USD_PER_S", "PLATFORM_LIMIT_USD", "WORKING_CAP_USD",
           "RESERVE_MARGIN", "SpendBudgetError", "hourly_rate_usd", "Ledger"]

SCHEMA = "dmgcd.modal_spend/1"
GPU_USD_PER_S = {"A100-40GB": 0.000608, "A100-80GB": 0.000747, "A10": 0.000275, "L40S": 0.000553, "H100": 0.001192,
                 "T4": 0.000150, "L4": 0.000206}
CPU_CORE_USD_PER_S = 0.0000131  # per physical core (2 vCPU)
MEM_GIB_USD_PER_S = 0.00000222
PLATFORM_LIMIT_USD = 30.0  # owner limit (2026-12-30): usage limit on Modal, spend limit 0 USD
WORKING_CAP_USD = 25.0  # ledger refuses beyond this: 5 USD (17 %) margin for billing granularity and estimate error
RESERVE_MARGIN = 1.10


class SpendBudgetError(DiskBudgetError):
    """A Modal call would exceed the campaign USD cap, or the ledger is inconsistent (exit 5, budget family)."""


def hourly_rate_usd(gpu: str | None, cpu_cores: float, mem_gib: float) -> float:
    """Full billed rate of one container in USD per hour (GPU + reserved CPU cores + reserved RAM)."""
    if gpu is not None and gpu not in GPU_USD_PER_S:
        raise SpendBudgetError(f"unknown GPU type {gpu!r}; expected one of {sorted(GPU_USD_PER_S)}",
                               context={"gpu": gpu})
    if cpu_cores < 0.125 or mem_gib < 0.125:
        raise SpendBudgetError(f"cpu_cores={cpu_cores}, mem_gib={mem_gib}: below the Modal minimum 0.125 core / 128 MiB")
    per_s = (GPU_USD_PER_S[gpu] if gpu else 0.0) + cpu_cores * CPU_CORE_USD_PER_S + mem_gib * MEM_GIB_USD_PER_S
    return per_s * 3600.0


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Ledger:
    """The ledger file; every mutation re-reads it and writes it atomically."""

    def __init__(self, path: Path, cap_usd: float = WORKING_CAP_USD) -> None:
        self.path, self.cap = Path(path), float(cap_usd)
        if self.cap > PLATFORM_LIMIT_USD:
            raise SpendBudgetError(f"cap {self.cap} USD exceeds the owner limit {PLATFORM_LIMIT_USD} USD")

    def load(self) -> dict[str, Any]:
        """Current document; a missing file is an empty ledger, an unreadable one is an error (never reset)."""
        if not self.path.is_file():
            return {"schema": SCHEMA, "cap_usd": self.cap, "entries": []}
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise SpendBudgetError(f"{self.path}: unreadable ledger ({e}); fix it by hand, it is never reset") from e
        if doc.get("schema") != SCHEMA or not isinstance(doc.get("entries"), list):
            raise SpendBudgetError(f"{self.path}: schema {doc.get('schema')!r}, expected {SCHEMA}")
        return doc

    def _save(self, doc: dict[str, Any]) -> None:
        atomic_write_text(self.path, json.dumps(doc, indent=2, sort_keys=True) + "\n")

    @staticmethod
    def committed_usd(doc: dict[str, Any]) -> float:
        """Settled costs plus the full value of every open reservation."""
        return sum(float(e["cost_usd"]) if e["state"] == "settled" else float(e["reserved_usd"]) for e in doc["entries"])

    def summary(self) -> dict[str, Any]:
        """Totals for reports."""
        doc = self.load()
        settled = [e for e in doc["entries"] if e["state"] == "settled"]
        return {"cap_usd": self.cap, "platform_limit_usd": PLATFORM_LIMIT_USD,
                "spent_usd": round(sum(float(e["cost_usd"]) for e in settled), 4),
                "open_reservations_usd": round(sum(float(e["reserved_usd"]) for e in doc["entries"] if e["state"] == "open"), 4),
                "committed_usd": round(self.committed_usd(doc), 4), "n_entries": len(doc["entries"])}

    def reserve(self, label: str, *, gpu: str | None, cpu_cores: float, mem_gib: float, timeout_s: float) -> dict[str, Any]:
        """Book the worst case of one call; raises :class:`SpendBudgetError` when it does not fit under the cap."""
        if not (0 < timeout_s <= 24 * 3600):
            raise SpendBudgetError(f"{label}: timeout_s={timeout_s}, expected 0 < timeout <= 86400 (Modal maximum)")
        rate = hourly_rate_usd(gpu, cpu_cores, mem_gib)
        need = math.ceil(rate * timeout_s / 3600.0 * RESERVE_MARGIN * 10000) / 10000
        doc = self.load()
        committed = self.committed_usd(doc)
        if committed + need > self.cap + 1e-9:
            raise SpendBudgetError(
                f"{label}: refused, committed {committed:.4f} USD + reservation {need:.4f} USD > cap {self.cap:.2f} USD",
                context={"committed_usd": committed, "reservation_usd": need, "cap_usd": self.cap}, status="REFUSED")
        entry = {"id": uuid.uuid4().hex[:12], "label": label, "state": "open", "reserved_at": _now(), "gpu": gpu,
                 "cpu_cores": cpu_cores, "mem_gib": mem_gib, "timeout_s": timeout_s, "rate_usd_per_h": round(rate, 6),
                 "reserved_usd": need, "cost_usd": None, "client_wall_s": None, "dashboard_usd": None}
        doc["entries"].append(entry)
        self._save(doc)
        return entry

    def _find(self, doc: dict[str, Any], entry_id: str) -> dict[str, Any]:
        for e in doc["entries"]:
            if e["id"] == entry_id:
                return e
        raise SpendBudgetError(f"{self.path}: no entry {entry_id!r}")

    def settle(self, entry_id: str, client_wall_s: float, outcome: str) -> dict[str, Any]:
        """Close an open reservation with the measured client wall time."""
        doc = self.load()
        e = self._find(doc, entry_id)
        if e["state"] != "open":
            raise SpendBudgetError(f"entry {entry_id} is already {e['state']}; an entry is settled once")
        if client_wall_s < 0:
            raise SpendBudgetError(f"entry {entry_id}: client_wall_s={client_wall_s} < 0")
        e.update(state="settled", settled_at=_now(), client_wall_s=round(client_wall_s, 1), outcome=outcome,
                 cost_usd=round(float(e["rate_usd_per_h"]) * client_wall_s / 3600.0, 4))
        self._save(doc)
        return e

    def reconcile(self, entry_id: str, dashboard_usd: float) -> dict[str, Any]:
        """Record the dashboard cost of a settled entry; the entry keeps the larger of the two figures."""
        doc = self.load()
        e = self._find(doc, entry_id)
        if e["state"] != "settled":
            raise SpendBudgetError(f"entry {entry_id} is {e['state']}; settle it before reconciling")
        e["dashboard_usd"] = float(dashboard_usd)
        e["cost_usd"] = round(max(float(e["cost_usd"]), float(dashboard_usd)), 4)
        self._save(doc)
        return e
