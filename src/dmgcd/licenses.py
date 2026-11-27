"""License registry and track enforcement (research vs commercial).

Registry: ``configs/data_registry.yaml`` (``groups`` + ``entries``). Every training config declares
``track: research|commercial`` and ``sources: [...]``; :func:`validate_track` must pass before a run.

Rules:

* commercial: EVERY expanded source and every ancestor must have ``commercial_ok is True``;
  ``unknown`` / ``false`` / unknown id -> :class:`LicenseTrackError` (exit 4). With
  ``purpose="package"`` additionally no entry may have ``gt_provenance: pending``.
* research: ``research_ok`` must not be ``false``; ``restricted`` needs
  ``allow_restricted_training`` (purpose ``train``) or ``allow_restricted_eval`` (purpose ``eval``);
  restricted sources can never be packaged.

CLI::

    python -m dmgcd.licenses render --out LICENSES.md
    python -m dmgcd.licenses check --track commercial --sources urbansarfloods
    python -m dmgcd.licenses check-upstream          # network
"""

from __future__ import annotations

import argparse
import datetime as _dt
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence, Union

from dmgcd.config import load_yaml_file
from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, LicenseTrackError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import project_root

__all__ = [
    "Evidence",
    "Entry",
    "Registry",
    "KINDS",
    "TRACKS",
    "PURPOSES",
    "default_registry_path",
    "load_registry",
    "resolve_sources",
    "validate_track",
    "aggregate_commercial_ok",
    "write_provenance",
    "derived_entry_from_provenance",
    "detect_license_file",
    "normalize_license_ids",
    "check_upstream",
    "render_markdown",
    "main",
]

log = logging.getLogger(__name__)

KINDS = ("dataset", "dataset_event", "weights", "code", "derived")
TRACKS = ("research", "commercial")
PURPOSES = ("train", "eval", "package")
CommercialOk = Union[bool, Literal["unknown"]]
ResearchOk = Union[bool, Literal["restricted"]]
_ENTRY_KEYS = {
    "id", "kind", "license_ids", "commercial_ok", "research_ok", "commercial_candidate", "evidence",
    "parents", "notes", "gt_provenance", "license_file", "timm_models",
}
_EVIDENCE_KEYS = {"url", "quote", "retrieved", "sha256_local"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNVERIFIED = "DO WERYFIKACJI"
DISCLAIMER = "To nie jest porada prawna; wagi trenowane na danych NC traktujemy jako NC."
BRIGHT_REPO = "Kullervo/BRIGHT"


@dataclass(frozen=True)
class Evidence:
    """One piece of license evidence (URL + verbatim quote)."""

    url: str
    quote: str
    retrieved: str | None
    sha256_local: str | None = None


@dataclass(frozen=True)
class Entry:
    """A registry entry (dataset, BRIGHT event, weights, code or a derived artifact)."""

    id: str
    kind: str
    license_ids: tuple[str, ...]
    commercial_ok: CommercialOk
    research_ok: ResearchOk
    commercial_candidate: bool = False
    evidence: tuple[Evidence, ...] = ()
    parents: tuple[str, ...] = ()
    notes: str = ""
    gt_provenance: str | None = None
    license_file: str | None = None
    timm_models: tuple[str, ...] = ()


@dataclass
class Registry:
    """Validated registry. ``entries`` keeps file order; ``groups`` maps ``bright:@name`` to ids."""

    entries: dict[str, Entry]
    groups: dict[str, list[str]] = field(default_factory=dict)
    path: Path | None = None

    def get(self, entry_id: str) -> Entry:
        """Return the entry or raise ``KeyError`` with the known ids."""
        try:
            return self.entries[entry_id]
        except KeyError:
            raise KeyError(f"unknown registry id {entry_id!r}") from None

    def expand(self, ids: Iterable[str]) -> tuple[list[str], list[str]]:
        """Expand groups (``bright:@rcore``) and wildcards (``bright:*``).

        Returns:
            ``(expanded_ids, unknown_ids)`` preserving order, without duplicates.
        """
        out: list[str] = []
        unknown: list[str] = []
        for raw in ids:
            sid = raw.strip()
            if sid in self.groups:
                cands = list(self.groups[sid])
            elif sid.endswith(":*"):
                prefix = sid[:-1]
                cands = [e for e in self.entries if e.startswith(prefix)]
                if not cands:
                    unknown.append(sid)
            elif sid in self.entries:
                cands = [sid]
            else:
                unknown.append(sid)
                cands = []
            for c in cands:
                if c not in out:
                    out.append(c)
        return out, unknown

    def with_ancestors(self, ids: Sequence[str]) -> list[Entry]:
        """Return entries for ``ids`` (in order) followed by their ancestors (de-duplicated).

        Raises:
            KeyError: unknown id. DataIntegrityError: parent cycle.
        """
        seen: dict[str, Entry] = {eid: self.get(eid) for eid in ids}

        def visit(eid: str, stack: tuple[str, ...]) -> None:
            if eid in stack:
                raise DataIntegrityError(f"parent cycle in registry: {' -> '.join((*stack, eid))}")
            for parent in self.get(eid).parents:
                if parent not in seen:
                    seen[parent] = self.get(parent)
                visit(parent, (*stack, eid))

        for eid in list(ids):
            visit(eid, ())
        return list(seen.values())

    def with_entries(self, extra: Iterable[Entry]) -> "Registry":
        """Return a new registry with ``extra`` entries added (ids unique, parents must exist)."""
        entries = dict(self.entries)
        for e in extra:
            if e.id in entries:
                raise DataIntegrityError(f"duplicate registry id {e.id!r}")
            entries[e.id] = e
        reg = Registry(entries=entries, groups=dict(self.groups), path=self.path)
        _check_references(reg)
        return reg


def default_registry_path() -> Path:
    """``<project_root>/configs/data_registry.yaml``."""
    return project_root() / "configs" / "data_registry.yaml"


_LICENSE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"Apache License,?\s+Version 2\.0", "Apache-2.0"),
    (r"\bMIT License\b|Permission is hereby granted, free of charge", "MIT"),
    (r"GNU LESSER GENERAL PUBLIC LICENSE", "LGPL"),
    (r"GNU AFFERO GENERAL PUBLIC LICENSE", "AGPL-3.0"),
    (r"GNU GENERAL PUBLIC LICENSE\s+Version 3", "GPL-3.0"),
    (r"GNU GENERAL PUBLIC LICENSE\s+Version 2", "GPL-2.0"),
    (r"Attribution-NonCommercial-ShareAlike 4\.0", "CC-BY-NC-SA-4.0"),
    (r"Attribution-NonCommercial 4\.0", "CC-BY-NC-4.0"),
    (r"Attribution 4\.0 International", "CC-BY-4.0"),
    (r"BSD 3-Clause|Redistribution and use in source and binary forms", "BSD"),
)


def detect_license_file(path: Path) -> list[str]:
    """Identify license ids in a LICENSE file by regex.

    Returns:
        Detected SPDX-like ids, ``["UNKNOWN"]`` when the file does not exist, or
        ``["UNKNOWN (unrecognised LICENSE)"]`` when nothing matches.
    """
    p = Path(path)
    if not p.is_file():
        return ["UNKNOWN"]
    text = p.read_text(encoding="utf-8", errors="replace")
    found = [lid for pat, lid in _LICENSE_PATTERNS if re.search(pat, text, flags=re.IGNORECASE)]
    if "LGPL" in found or "AGPL-3.0" in found:
        found = [f for f in found if not f.startswith("GPL")]
    return found or ["UNKNOWN (unrecognised LICENSE)"]


_CC_RE = re.compile(r"\bcc[-\s]?by(?:[-\s](?:nc|sa|nd)){0,2}[-\s]\d\.\d\b", re.IGNORECASE)


def normalize_license_ids(texts: Iterable[str]) -> set[str]:
    """Extract canonical Creative Commons ids (e.g. ``CC-BY-NC-4.0``) from free text."""
    out: set[str] = set()
    for t in texts:
        for m in _CC_RE.finditer(t):
            out.add(re.sub(r"[-\s]+", "-", m.group(0).upper()))
    return out


def _bad(msg: str, **ctx: Any) -> DataIntegrityError:
    return DataIntegrityError(msg, context=ctx)


def _parse_evidence(eid: str, items: Any) -> tuple[Evidence, ...]:
    if not isinstance(items, list):
        raise _bad(f"{eid}: evidence must be a list", entry=eid)
    out = []
    for i, ev in enumerate(items):
        if not isinstance(ev, Mapping):
            raise _bad(f"{eid}: evidence[{i}] must be a mapping", entry=eid)
        keys = set(ev)
        if keys != _EVIDENCE_KEYS:
            raise _bad(
                f"{eid}: evidence[{i}] keys {sorted(keys)} != {sorted(_EVIDENCE_KEYS)}", entry=eid
            )
        retrieved = ev["retrieved"]
        if isinstance(retrieved, (_dt.date, _dt.datetime)):
            retrieved = retrieved.isoformat()[:10]
        if retrieved is not None and not (isinstance(retrieved, str) and _DATE_RE.match(retrieved)):
            raise _bad(f"{eid}: evidence[{i}].retrieved must be YYYY-MM-DD or null, got {retrieved!r}", entry=eid)
        if not isinstance(ev["url"], str) or not ev["url"].startswith(("http://", "https://", "file:")):
            raise _bad(f"{eid}: evidence[{i}].url must be an http(s)/file URL", entry=eid)
        if not isinstance(ev["quote"], str) or not ev["quote"].strip():
            raise _bad(f"{eid}: evidence[{i}].quote must be a non-empty string", entry=eid)
        if retrieved is None and not ev["quote"].startswith(_UNVERIFIED):
            raise _bad(f"{eid}: evidence[{i}] without 'retrieved' must start with '{_UNVERIFIED}'", entry=eid)
        sha = ev["sha256_local"]
        if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            raise _bad(f"{eid}: evidence[{i}].sha256_local must be 64 hex chars or null", entry=eid)
        out.append(Evidence(url=ev["url"], quote=ev["quote"], retrieved=retrieved, sha256_local=sha))
    return tuple(out)


def _str_list(eid: str, key: str, val: Any) -> tuple[str, ...]:
    if not isinstance(val, list) or not all(isinstance(v, str) and v for v in val):
        raise _bad(f"{eid}: {key} must be a list of non-empty strings, got {val!r}", entry=eid, key=key)
    return tuple(val)


def _parse_entry(raw: Any, root: Path) -> Entry:
    if not isinstance(raw, Mapping):
        raise _bad(f"registry entry must be a mapping, got {type(raw).__name__}")
    eid = raw.get("id")
    if not isinstance(eid, str) or not eid:
        raise _bad(f"registry entry without valid id: {dict(raw)!r}")
    unknown = set(raw) - _ENTRY_KEYS
    if unknown:
        raise _bad(f"{eid}: unknown keys {sorted(unknown)}", entry=eid)
    missing = {"kind", "license_ids", "commercial_ok", "research_ok", "evidence", "parents"} - set(raw)
    if missing:
        raise _bad(f"{eid}: missing keys {sorted(missing)}", entry=eid)
    kind = raw["kind"]
    if kind not in KINDS:
        raise _bad(f"{eid}: kind {kind!r} not in {KINDS}", entry=eid)
    cok = raw["commercial_ok"]
    if not (cok is True or cok is False or cok == "unknown"):
        raise _bad(f"{eid}: commercial_ok must be true|false|unknown, got {cok!r}", entry=eid)
    rok = raw["research_ok"]
    if not (rok is True or rok is False or rok == "restricted"):
        raise _bad(f"{eid}: research_ok must be true|restricted|false, got {rok!r}", entry=eid)
    cand = raw.get("commercial_candidate", False)
    if not isinstance(cand, bool):
        raise _bad(f"{eid}: commercial_candidate must be bool", entry=eid)
    license_ids = _str_list(eid, "license_ids", raw["license_ids"])
    license_file = raw.get("license_file")
    if license_file is not None:
        if not isinstance(license_file, str):
            raise _bad(f"{eid}: license_file must be a string path", entry=eid)
        license_ids = tuple(detect_license_file(root / license_file))
    gt = raw.get("gt_provenance")
    if gt is not None and not isinstance(gt, str):
        raise _bad(f"{eid}: gt_provenance must be a string or absent", entry=eid)
    notes = raw.get("notes", "") or ""
    if not isinstance(notes, str):
        raise _bad(f"{eid}: notes must be a string", entry=eid)
    return Entry(
        id=eid,
        kind=kind,
        license_ids=license_ids,
        commercial_ok=cok,
        research_ok=rok,
        commercial_candidate=cand,
        evidence=_parse_evidence(eid, raw["evidence"]),
        parents=_str_list(eid, "parents", raw["parents"]) if raw["parents"] else (),
        notes=notes,
        gt_provenance=gt,
        license_file=license_file,
        timm_models=_str_list(eid, "timm_models", raw["timm_models"]) if raw.get("timm_models") else (),
    )


def _check_references(reg: Registry) -> None:
    for e in reg.entries.values():
        for p in e.parents:
            if p not in reg.entries:
                raise _bad(f"{e.id}: unknown parent {p!r}", entry=e.id, parent=p)
    for g, members in reg.groups.items():
        for m in members:
            if m not in reg.entries:
                raise _bad(f"group {g}: unknown member {m!r}", group=g, member=m)
    for e in reg.entries.values():
        reg.with_ancestors([e.id])


def load_registry(path: Path | None = None) -> Registry:
    """Load and validate the registry.

    ``license_file`` (relative to the project root) overrides ``license_ids`` with ids detected in
    that file (missing file -> ``["UNKNOWN"]``).

    Raises:
        DataIntegrityError: schema violation, duplicate id, unknown parent/group member, parent cycle.
        ConfigMismatchError: file missing or YAML invalid.
    """
    p = Path(path) if path is not None else default_registry_path()
    data = load_yaml_file(p)
    unknown = set(data) - {"groups", "entries"}
    if unknown:
        raise _bad(f"{p}: unknown top-level keys {sorted(unknown)}", path=str(p))
    root = project_root()
    entries: dict[str, Entry] = {}
    for raw in data.get("entries") or []:
        e = _parse_entry(raw, root)
        if e.id in entries:
            raise _bad(f"{p}: duplicate registry id {e.id!r}", path=str(p), entry=e.id)
        entries[e.id] = e
    groups_raw = data.get("groups") or {}
    if not isinstance(groups_raw, Mapping):
        raise _bad(f"{p}: groups must be a mapping")
    groups = {str(k): list(_str_list(str(k), "members", v)) for k, v in groups_raw.items()}
    reg = Registry(entries=entries, groups=groups, path=p)
    _check_references(reg)
    return reg


def resolve_sources(ids: list[str], registry: Registry | None = None) -> list[Entry]:
    """Expand ``ids`` (groups, ``prefix:*``) and append all ancestors.

    Raises:
        LicenseTrackError: an id is not in the registry (exit 4).
    """
    reg = registry if registry is not None else load_registry()
    expanded, unknown = reg.expand(ids)
    if unknown:
        raise LicenseTrackError(
            f"unknown license source id(s): {unknown}", context={"unknown": unknown, "known": sorted(reg.entries)}
        )
    return reg.with_ancestors(expanded)


def validate_track(
    track: str,
    source_ids: list[str],
    registry: Registry | None = None,
    allow_restricted_training: bool = False,
    allow_restricted_eval: bool = False,
    purpose: str = "train",
) -> None:
    """Enforce the license track for ``source_ids``; returns ``None`` when allowed.

    Raises:
        LicenseTrackError: any violation; ``context["failures"]`` lists ``[id, reason]`` pairs.
    """
    if track not in TRACKS:
        raise LicenseTrackError(f"track must be one of {TRACKS}, got {track!r}", context={"track": track})
    if purpose not in PURPOSES:
        raise LicenseTrackError(f"purpose must be one of {PURPOSES}, got {purpose!r}", context={"purpose": purpose})
    if not source_ids:
        raise LicenseTrackError("empty sources list: every run must declare its sources")
    reg = registry if registry is not None else load_registry()
    expanded, unknown = reg.expand(source_ids)
    failures: list[list[str]] = [[u, "unknown id (not in registry)"] for u in unknown]
    entries = reg.with_ancestors(expanded) if expanded else []
    for e in entries:
        if track == "commercial":
            if e.commercial_ok is not True:
                reason = f"commercial_ok={e.commercial_ok}"
                if e.commercial_candidate:
                    reason += " (commercial_candidate: needs written confirmation, not ok)"
                failures.append([e.id, reason])
            if purpose == "package" and e.gt_provenance == "pending":
                failures.append([e.id, "gt_provenance=pending blocks packaging"])
        else:
            if e.research_ok is False:
                failures.append([e.id, "research_ok=false"])
            elif e.research_ok == "restricted":
                ok = (purpose == "train" and allow_restricted_training) or (purpose == "eval" and allow_restricted_eval)
                if not ok:
                    flag = {"train": "allow_restricted_training", "eval": "allow_restricted_eval"}.get(purpose)
                    failures.append(
                        [e.id, f"research_ok=restricted requires {flag}" if flag else "restricted sources cannot be packaged"]
                    )
    if failures:
        lines = "; ".join(f"{i}: {r}" for i, r in failures)
        raise LicenseTrackError(
            f"track={track} purpose={purpose}: {len(failures)} violation(s): {lines}",
            context={"track": track, "purpose": purpose, "sources": source_ids, "failures": failures},
        )


def aggregate_commercial_ok(entries: Iterable[Entry]) -> CommercialOk:
    """Tri-state AND: ``False`` if any False, else ``"unknown"`` if any unknown, else ``True``."""
    vals = [e.commercial_ok for e in entries]
    if any(v is False for v in vals):
        return False
    if any(v == "unknown" for v in vals):
        return "unknown"
    return True


def _aggregate_research_ok(entries: Iterable[Entry]) -> ResearchOk:
    vals = [e.research_ok for e in entries]
    if any(v is False for v in vals):
        return False
    if any(v == "restricted" for v in vals):
        return "restricted"
    return True


def write_provenance(
    run_dir: Path,
    source_ids: list[str],
    parents: list[str] | None = None,
    *,
    registry: Registry | None = None,
    track: str | None = None,
) -> Path:
    """Write ``run_dir/provenance.json``.

    Args:
        run_dir: run directory.
        source_ids: sources as declared in the config (may contain groups).
        parents: explicit parent ids of the run's artifacts; default = all resolved sources and
            their ancestors.
        registry: registry (default: :func:`load_registry`).
        track: declared track, recorded verbatim.

    Returns:
        Path of the written file.

    Raises:
        LicenseTrackError: unknown source or parent id.
    """
    reg = registry if registry is not None else load_registry()
    resolved = resolve_sources(source_ids, reg)
    parent_ids = list(parents) if parents is not None else [e.id for e in resolved]
    parent_entries = resolve_sources(parent_ids, reg)
    payload = {
        "sources": list(source_ids),
        "resolved": [e.id for e in resolved],
        "parents": parent_ids,
        "license_ids": {e.id: list(e.license_ids) for e in parent_entries},
        "commercial_ok": aggregate_commercial_ok(parent_entries),
        "research_ok": _aggregate_research_ok(parent_entries),
        "gt_provenance_pending": sorted(e.id for e in parent_entries if e.gt_provenance == "pending"),
        "track": track,
        "registry_sha256": sha256_file(reg.path) if reg.path is not None and reg.path.is_file() else None,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    return atomic_write_json(Path(run_dir) / "provenance.json", payload)


def derived_entry_from_provenance(path: Path, entry_id: str | None = None) -> Entry:
    """Build a ``kind: derived`` entry (e.g. trained weights) from a ``provenance.json``.

    Its ``parents`` are the provenance parents, ``commercial_ok``/``research_ok`` their aggregate.

    Raises:
        DataIntegrityError: file missing or malformed.
    """
    import json

    p = Path(path)
    if p.is_dir():
        p = p / "provenance.json"
    try:
        prov = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataIntegrityError(f"cannot read provenance {p}: {exc}", context={"path": str(p)}) from exc
    for key in ("parents", "commercial_ok", "research_ok", "license_ids"):
        if key not in prov:
            raise DataIntegrityError(f"provenance {p} lacks key {key!r}", context={"path": str(p)})
    lic = sorted({lid for ids in prov["license_ids"].values() for lid in ids})
    pending = prov.get("gt_provenance_pending") or []
    return Entry(
        id=entry_id or f"derived:{p.parent.name}",
        kind="derived",
        license_ids=tuple(lic),
        commercial_ok=prov["commercial_ok"],
        research_ok=prov["research_ok"],
        commercial_candidate=False,
        evidence=(
            Evidence(
                url=p.resolve().as_uri(),
                quote="provenance.json of the producing run",
                retrieved=_dt.date.today().isoformat(),
                sha256_local=sha256_file(p),
            ),
        ),
        parents=tuple(prov["parents"]),
        notes=f"derived from run {p.parent.name}",
        gt_provenance="pending" if pending else None,
    )


def check_upstream(registry: Registry | None = None, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Download the BRIGHT README from HF, archive it as evidence and compare its license ids.

    Saves ``licenses/evidence/bright_README_<YYYY-MM-DD>.md`` and ``<same>.sha256``.

    Returns:
        ``{"status": "OK"|"UPSTREAM_CHANGED", "registry_ids", "upstream_ids", "file", "sha256"}``.

    Raises:
        RemoteIOError: the README cannot be downloaded.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    from dmgcd.errors import RemoteIOError

    reg = registry if registry is not None else load_registry()
    ev_dir = Path(evidence_dir) if evidence_dir is not None else project_root() / "licenses" / "evidence"
    try:
        local = Path(hf_hub_download(BRIGHT_REPO, "README.md", repo_type="dataset"))
    except (HfHubHTTPError, OSError) as exc:
        raise RemoteIOError(f"cannot download {BRIGHT_REPO}/README.md: {exc}", context={"repo": BRIGHT_REPO}) from exc
    ev_dir.mkdir(parents=True, exist_ok=True)
    dst = ev_dir / f"bright_README_{_dt.date.today().isoformat()}.md"
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copyfile(local, tmp)
    from dmgcd.io_utils import replace_with_retry

    replace_with_retry(tmp, dst)
    digest = sha256_file(dst)
    atomic_write_text(dst.with_suffix(dst.suffix + ".sha256"), f"{digest}  {dst.name}\n")
    upstream = normalize_license_ids([dst.read_text(encoding="utf-8")])
    registered = normalize_license_ids(reg.get("bright").license_ids)
    status = "OK" if upstream == registered else "UPSTREAM_CHANGED"
    return {
        "status": status,
        "registry_ids": sorted(registered),
        "upstream_ids": sorted(upstream),
        "added_upstream": sorted(upstream - registered),
        "removed_upstream": sorted(registered - upstream),
        "file": dst,
        "sha256": digest,
    }


# --------------------------------------------------------------------------- rendering
def _fmt(v: Any) -> str:
    return "true" if v is True else "false" if v is False else str(v)


def _timm_license(model: str) -> str:
    try:
        import timm

        cfg = timm.models.get_pretrained_cfg(model)
    except (ImportError, RuntimeError, KeyError, ValueError) as exc:
        return f"n/a ({type(exc).__name__})"
    lic = getattr(cfg, "license", None) if cfg is not None else None
    return str(lic) if lic else "not declared in pretrained_cfg"


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render_markdown(reg: Registry) -> str:
    """Render ``LICENSES.md`` (deterministic: depends only on the registry and installed timm)."""
    sha = sha256_file(reg.path) if reg.path is not None and reg.path.is_file() else "n/a"
    lines = [
        "# LICENSES — dmgcd",
        "",
        f"> **{DISCLAIMER}**",
        "",
        f"Wygenerowane przez `python -m dmgcd.licenses render` z `configs/data_registry.yaml` (sha256 `{sha[:16]}…`).",
        "Nie edytuj ręcznie — zmień rejestr i wygeneruj ponownie.",
        "",
    ]
    sections = [("Datasety", "dataset"), ("Zdarzenia BRIGHT", "dataset_event"), ("Wagi", "weights"), ("Kod", "code"), ("Artefakty pochodne", "derived")]
    for title, kind in sections:
        rows = [e for e in reg.entries.values() if e.kind == kind]
        if not rows:
            continue
        lines += [f"## {title}", "", "| id | licencje | commercial_ok | research_ok | kandydat C | uwagi | dowody |", "|---|---|---|---|---|---|---|"]
        for e in rows:
            ev = ", ".join(
                f"[{i + 1}]({x.url})" + ("" if x.retrieved else " (DO WERYFIKACJI)") for i, x in enumerate(e.evidence)
            ) or "—"
            notes = e.notes + (f"; gt_provenance: {e.gt_provenance}" if e.gt_provenance else "")
            lines.append(
                f"| `{e.id}` | {_md_escape(', '.join(e.license_ids))} | {_fmt(e.commercial_ok)} | {_fmt(e.research_ok)} | "
                f"{'tak' if e.commercial_candidate else '—'} | {_md_escape(notes) or '—'} | {ev} |"
            )
        lines.append("")
        if kind == "weights":
            for e in rows:
                for m in e.timm_models:
                    lines.append(f"- `{e.id}` / timm `{m}`: pretrained_cfg.license = {_timm_license(m)}")
            lines.append("")
    if reg.groups:
        lines += ["## Grupy", ""]
        for g, members in reg.groups.items():
            lines.append(f"- `{g}` ({len(members)}): " + ", ".join(f"`{m}`" for m in members))
        lines.append("")
    allowed = [e.id for e in reg.entries.values() if e.research_ok is True]
    restricted = [e.id for e in reg.entries.values() if e.research_ok == "restricted"]
    banned = [e.id for e in reg.entries.values() if e.research_ok is False]
    lines += [
        "## Tor research",
        "",
        "- dozwolone: " + (", ".join(f"`{i}`" for i in allowed) or "—"),
        "- restricted (tylko z `allow_restricted_training` / `allow_restricted_eval`, nigdy w paczce): "
        + (", ".join(f"`{i}`" for i in restricted) or "—"),
        "- zabronione: " + (", ".join(f"`{i}`" for i in banned) or "—"),
        "",
        "## Tor commercial",
        "",
        "Wymaga `commercial_ok: true` dla każdego źródła i każdego rodzica; `unknown` = zakaz.",
        "",
    ]
    c_ok = [e for e in reg.entries.values() if e.commercial_ok is True]
    c_cand = [e.id for e in reg.entries.values() if e.commercial_candidate and e.commercial_ok is not True]
    c_unknown = [e.id for e in reg.entries.values() if e.commercial_ok == "unknown"]
    lines += [
        "- dozwolone: " + (", ".join(f"`{e.id}`" for e in c_ok) or "—"),
        "- blokada pakowania (`gt_provenance: pending`): "
        + (", ".join(f"`{e.id}`" for e in c_ok if e.gt_provenance == "pending") or "—"),
        "- kandydaci (wymagają pisemnego potwierdzenia, obecnie zakaz): " + (", ".join(f"`{i}`" for i in c_cand) or "—"),
        "- unknown (zakaz do wyjaśnienia): " + (", ".join(f"`{i}`" for i in c_unknown) or "—"),
        "- pozostałe: zakaz (`commercial_ok: false`).",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def _split_sources(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        out += [s for s in (x.strip() for x in v.split(",")) if s]
    return out


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.licenses", description="license registry tools")
    p.add_argument("--registry", type=Path, default=None, help="registry YAML (default configs/data_registry.yaml)")
    p.add_argument("--report-dir", type=Path, default=Path("reports"))
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="write LICENSES.md")
    r.add_argument("--out", type=Path, default=Path("LICENSES.md"))
    c = sub.add_parser("check", help="validate a track for a list of sources")
    c.add_argument("--track", choices=TRACKS, required=True)
    c.add_argument("--sources", nargs="+", required=True, help="ids, groups (bright:@rcore) or wildcards; comma or space separated")
    c.add_argument("--purpose", choices=PURPOSES, default="train")
    c.add_argument("--allow-restricted-training", action="store_true")
    c.add_argument("--allow-restricted-eval", action="store_true")
    sub.add_parser("check-upstream", help="download BRIGHT README and compare license ids (network)")
    return p.parse_args(argv)


@cli_entry("report-dir", command="licenses")
def main(argv: list[str]) -> CliResult:
    """CLI entry: ``render`` | ``check`` | ``check-upstream``."""
    args = _parse_args(argv)
    setup_logging(None, "INFO")
    reg = load_registry(args.registry)
    if args.cmd == "render":
        path = atomic_write_text(args.out, render_markdown(reg))
        return CliResult(details={"out": path}, summary=[f"LICENSES rendered -> {path}"])
    if args.cmd == "check":
        sources = _split_sources(args.sources)
        try:
            validate_track(
                args.track,
                sources,
                reg,
                allow_restricted_training=args.allow_restricted_training,
                allow_restricted_eval=args.allow_restricted_eval,
                purpose=args.purpose,
            )
        except LicenseTrackError as exc:
            failures = exc.context.get("failures", [])
            print(f"license check FAILED: track={args.track} purpose={args.purpose} -> {len(failures)} violation(s)")
            for fid, reason in failures:
                print(f"  - {fid}: {reason}")
            raise
        resolved = [e.id for e in resolve_sources(sources, reg)]
        return CliResult(
            details={"track": args.track, "purpose": args.purpose, "resolved": resolved},
            summary=[f"license check OK: track={args.track} purpose={args.purpose} sources={resolved}"],
        )
    if args.cmd == "check-upstream":
        res = check_upstream(reg)
        summary = [
            f"upstream BRIGHT README: {res['status']} registry={res['registry_ids']} upstream={res['upstream_ids']}",
            f"  evidence -> {res['file']} (sha256 {res['sha256'][:16]}…)",
        ]
        if res["status"] != "OK":
            for line in summary:
                print(line)
            raise DataIntegrityError(
                f"BRIGHT README licenses changed: +{res['added_upstream']} -{res['removed_upstream']}",
                context=res,
                status="UPSTREAM_CHANGED",
            )
        return CliResult(details=res, summary=summary)
    raise ConfigMismatchError(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
