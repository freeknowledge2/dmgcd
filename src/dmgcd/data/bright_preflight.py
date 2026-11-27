"""BRIGHT preflight: verify the HF dataset layout by reading only the ZIP central directories.

``python -m dmgcd.data.bright_preflight --out reports``

Steps:

1. ``HfApi().list_repo_tree(Kullervo/BRIGHT, recursive=True)`` -> file sizes, pinned commit sha;
2. ``pre-event.zip``, ``post-event.zip``, ``target.zip`` opened remotely (``open_remote_zip``) — only
   the central directory is downloaded (a few MB of traffic);
3. every member name must match :data:`NAME_RE` and its ``kind`` must fit the archive, otherwise
   :class:`DataIntegrityError` with up to 20 examples;
4. per event: counts of pre/post/target, complete triplets, packed/unpacked sizes, median pre
   compression ratio;
5. comparison with ``configs/bright_expectations.yaml``; any deviation -> status ``MISMATCH``, exit 3.

Outputs: ``<out>/bright_preflight.json`` and ``<out>/bright_preflight.md``.
"""

from __future__ import annotations

import argparse
import logging
import re
import statistics
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from dmgcd.config import load_yaml_config
from dmgcd.errors import CliResult, DataIntegrityError, RemoteIOError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import project_root

__all__ = [
    "NAME_RE",
    "KINDS",
    "BrightExpectations",
    "ArchiveNames",
    "parse_member_names",
    "summarize_events",
    "compare_with_expectations",
    "run_preflight",
    "render_markdown",
    "main",
]

log = logging.getLogger(__name__)

NAME_RE = re.compile(
    r"^(?:[^/]+/)?(?P<event>[a-z0-9_\-]+?)_(?P<idx>\d+)_(?P<kind>pre_disaster|post_disaster|building_damage)\.tif$"
)
KINDS: dict[str, str] = {"pre": "pre_disaster", "post": "post_disaster", "target": "building_damage"}
MAX_EXAMPLES = 20


@dataclass
class ArchiveNames:
    """File names of the three benchmark archives inside the HF repo."""

    pre: str = "pre-event.zip"
    post: str = "post-event.zip"
    target: str = "target.zip"


@dataclass
class BrightExpectations:
    """Schema of ``configs/bright_expectations.yaml``."""

    repo_id: str
    n_events: int
    n_triplets: int
    events: list[str]
    repo_type: str = "dataset"
    revision: str = "main"
    archives: ArchiveNames = field(default_factory=ArchiveNames)
    per_event_triplets: dict[str, int] = field(default_factory=dict)
    max_median_pre_compression_ratio: float = 20.0


@dataclass
class MemberRecord:
    """One parsed archive member."""

    archive: str
    name: str
    event: str
    idx: str
    kind: str
    file_size: int
    compress_size: int


def parse_member_names(archive_key: str, infos: Iterable[zipfile.ZipInfo]) -> tuple[list[MemberRecord], list[str]]:
    """Parse member names of one archive with :data:`NAME_RE`.

    Directory entries (names ending with ``/``) are ignored. A member whose ``kind`` does not belong
    to ``archive_key`` (e.g. ``post_disaster`` inside the pre archive) counts as a failed match.

    Args:
        archive_key: ``"pre"``, ``"post"`` or ``"target"``.
        infos: ZIP members.

    Returns:
        ``(records, failures)`` where ``failures`` are human readable descriptions.

    Raises:
        ValueError: unknown ``archive_key``.
    """
    if archive_key not in KINDS:
        raise ValueError(f"archive_key must be one of {sorted(KINDS)}, got {archive_key!r}")
    records: list[MemberRecord] = []
    failures: list[str] = []
    for zi in infos:
        if zi.is_dir():
            continue
        m = NAME_RE.match(zi.filename)
        if m is None:
            failures.append(f"{archive_key}: {zi.filename} (regex)")
            continue
        if m.group("kind") != KINDS[archive_key]:
            failures.append(f"{archive_key}: {zi.filename} (kind {m.group('kind')} in {archive_key} archive)")
            continue
        records.append(
            MemberRecord(
                archive=archive_key,
                name=zi.filename,
                event=m.group("event"),
                idx=m.group("idx"),
                kind=m.group("kind"),
                file_size=int(zi.file_size),
                compress_size=int(zi.compress_size),
            )
        )
    return records, failures


def summarize_events(records: Iterable[MemberRecord]) -> dict[str, dict[str, Any]]:
    """Aggregate parsed members per event.

    Returns:
        ``{event: {n_pre, n_post, n_target, n_triplets, n_duplicates, packed_bytes, unpacked_bytes,
        median_pre_compression_ratio, incomplete_examples}}`` sorted by event name.
    """
    keys: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"pre": set(), "post": set(), "target": set()})
    dups: dict[str, int] = defaultdict(int)
    packed: dict[str, int] = defaultdict(int)
    unpacked: dict[str, int] = defaultdict(int)
    pre_ratios: dict[str, list[float]] = defaultdict(list)
    for r in records:
        bucket = keys[r.event][r.archive]
        if r.idx in bucket:
            dups[r.event] += 1
        bucket.add(r.idx)
        packed[r.event] += r.compress_size
        unpacked[r.event] += r.file_size
        if r.archive == "pre":
            pre_ratios[r.event].append(r.file_size / r.compress_size if r.compress_size > 0 else float("inf"))
    out: dict[str, dict[str, Any]] = {}
    for ev in sorted(keys):
        k = keys[ev]
        complete = k["pre"] & k["post"] & k["target"]
        incomplete = sorted((k["pre"] | k["post"] | k["target"]) - complete)
        ratios = pre_ratios.get(ev, [])
        out[ev] = {
            "n_pre": len(k["pre"]),
            "n_post": len(k["post"]),
            "n_target": len(k["target"]),
            "n_triplets": len(complete),
            "n_duplicates": dups.get(ev, 0),
            "packed_bytes": packed[ev],
            "unpacked_bytes": unpacked[ev],
            "median_pre_compression_ratio": statistics.median(ratios) if ratios else None,
            "incomplete_examples": incomplete[:MAX_EXAMPLES],
        }
    return out


def compare_with_expectations(
    events: dict[str, dict[str, Any]], exp: BrightExpectations
) -> tuple[list[str], list[str]]:
    """Compare per-event summaries with expectations.

    Returns:
        ``(mismatches, warnings)``; non-empty ``mismatches`` means status ``MISMATCH``.
    """
    mismatches: list[str] = []
    warnings: list[str] = []
    found = set(events)
    expected = set(exp.events)
    if len(found) != exp.n_events:
        mismatches.append(f"n_events: found {len(found)}, expected {exp.n_events}")
    if found - expected:
        mismatches.append(f"unexpected events: {sorted(found - expected)}")
    if expected - found:
        mismatches.append(f"missing events: {sorted(expected - found)}")
    total = sum(e["n_triplets"] for e in events.values())
    if total != exp.n_triplets:
        mismatches.append(f"n_triplets: found {total}, expected {exp.n_triplets}")
    for ev, n_exp in sorted(exp.per_event_triplets.items()):
        n = events.get(ev, {}).get("n_triplets", 0)
        if n != n_exp:
            mismatches.append(f"{ev}: triplets found {n}, expected {n_exp}")
    for ev, e in events.items():
        if e["n_duplicates"]:
            mismatches.append(f"{ev}: {e['n_duplicates']} duplicate member index(es)")
        if e["incomplete_examples"]:
            warnings.append(
                f"{ev}: incomplete triplets (pre={e['n_pre']} post={e['n_post']} target={e['n_target']}), "
                f"e.g. idx {e['incomplete_examples'][:5]}"
            )
        ratio = e["median_pre_compression_ratio"]
        if ratio is not None and ratio > exp.max_median_pre_compression_ratio:
            warnings.append(
                f"{ev}: median pre compression ratio {ratio:.1f} > {exp.max_median_pre_compression_ratio} "
                "(possibly empty/placeholder images)"
            )
    return mismatches, warnings


def _gb(n: int) -> float:
    return n / 1024**3


def render_markdown(report: dict[str, Any]) -> str:
    """Render the preflight report as a Markdown document with a per-event table."""
    lines = [
        "# BRIGHT preflight",
        "",
        f"- status: **{report['status']}**",
        f"- repo: `{report['repo_id']}` @ `{report['revision_sha']}`",
        f"- events: {report['totals']['n_events']} | complete triplets: {report['totals']['n_triplets']}",
        f"- packed: {report['totals']['packed_gb']:.2f} GB | unpacked: {report['totals']['unpacked_gb']:.2f} GB",
        f"- network traffic for central directories: {report['traffic_bytes'] / 1024**2:.1f} MiB",
        "",
        "| event | pre | post | target | triplets | expected | packed GB | unpacked GB | median pre ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    exp = report.get("expected_per_event", {})
    for ev, e in report["events"].items():
        ratio = e["median_pre_compression_ratio"]
        lines.append(
            f"| {ev} | {e['n_pre']} | {e['n_post']} | {e['n_target']} | {e['n_triplets']} | "
            f"{exp.get(ev, '—')} | {_gb(e['packed_bytes']):.3f} | {_gb(e['unpacked_bytes']):.3f} | "
            f"{'—' if ratio is None else f'{ratio:.2f}'} |"
        )
    lines += ["", "## Archives", "", "| archive | file | size GB | members |", "|---|---|---:|---:|"]
    for key, a in report["archives"].items():
        lines.append(f"| {key} | {a['path']} | {_gb(a['size_bytes']):.3f} | {a['n_members']} |")
    lines += ["", "## Mismatches", ""] + ([f"- {m}" for m in report["mismatches"]] or ["- none"])
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in report["warnings"]] or ["- none"])
    return "\n".join(lines) + "\n"


def run_preflight(exp: BrightExpectations, *, block_size: int = 1024 * 1024) -> dict[str, Any]:
    """Run the remote preflight against the Hub and return the report dict (status OK or MISMATCH).

    Raises:
        RemoteIOError: Hub listing or HTTP Range access failed.
        DataIntegrityError: an archive is missing, sizes disagree, or member names fail the regex.
    """
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub.utils import HfHubHTTPError

    from dmgcd.remote_zip import open_remote_zip

    api = HfApi()
    try:
        info = api.dataset_info(exp.repo_id, revision=exp.revision)
        sha = info.sha or exp.revision
        tree = list(api.list_repo_tree(exp.repo_id, repo_type=exp.repo_type, revision=sha, recursive=True))
    except (HfHubHTTPError, OSError) as exc:
        raise RemoteIOError(f"cannot list {exp.repo_id}@{exp.revision}: {exc}", context={"repo_id": exp.repo_id}) from exc
    sizes = {getattr(t, "path", ""): getattr(t, "size", None) for t in tree}
    archives_cfg = {"pre": exp.archives.pre, "post": exp.archives.post, "target": exp.archives.target}
    missing = [p for p in archives_cfg.values() if p not in sizes]
    if missing:
        raise DataIntegrityError(
            f"{exp.repo_id}@{sha}: archives missing from repo tree: {missing}",
            context={"missing": missing, "repo_files": sorted(sizes)},
        )
    all_records: list[MemberRecord] = []
    failures: list[str] = []
    archives: dict[str, dict[str, Any]] = {}
    traffic = 0
    for key, path in archives_cfg.items():
        url = hf_hub_url(exp.repo_id, path, repo_type=exp.repo_type, revision=sha)
        log.info("reading central directory of %s (%s GB)", path, f"{(sizes[path] or 0) / 1024**3:.2f}")
        zf = open_remote_zip(url, block_size=block_size, cache_mb=64)
        try:
            infos = zf.infolist()
            http = zf.http  # type: ignore[attr-defined]
            if sizes[path] is not None and int(sizes[path]) != http.size:
                raise DataIntegrityError(
                    f"{path}: tree size {sizes[path]} != HTTP Content-Length {http.size}",
                    context={"path": path, "tree_size": sizes[path], "http_size": http.size},
                )
            recs, fails = parse_member_names(key, infos)
            all_records += recs
            failures += fails
            archives[key] = {
                "path": path,
                "size_bytes": http.size,
                "n_members": sum(1 for zi in infos if not zi.is_dir()),
                "n_matched": len(recs),
                "traffic_bytes": http.bytes_downloaded,
                "requests": http.requests_made,
            }
            traffic += http.bytes_downloaded
        finally:
            zf.close()
    if failures:
        raise DataIntegrityError(
            f"{len(failures)} member name(s) do not match {NAME_RE.pattern}; examples: {failures[:MAX_EXAMPLES]}",
            context={"n_failures": len(failures), "examples": failures[:MAX_EXAMPLES]},
        )
    events = summarize_events(all_records)
    mismatches, warnings = compare_with_expectations(events, exp)
    return {
        "status": "MISMATCH" if mismatches else "OK",
        "repo_id": exp.repo_id,
        "revision": exp.revision,
        "revision_sha": sha,
        "archives": archives,
        "totals": {
            "n_events": len(events),
            "n_triplets": sum(e["n_triplets"] for e in events.values()),
            "packed_gb": _gb(sum(e["packed_bytes"] for e in events.values())),
            "unpacked_gb": _gb(sum(e["unpacked_bytes"] for e in events.values())),
        },
        "events": events,
        "expected_per_event": dict(exp.per_event_triplets),
        "mismatches": mismatches,
        "warnings": warnings,
        "traffic_bytes": traffic,
        "repo_tree_sizes": {k: v for k, v in sorted(sizes.items()) if v is not None},
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.bright_preflight", description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("reports"), help="output directory for reports")
    p.add_argument(
        "--expectations",
        type=Path,
        default=None,
        help="expectations YAML (default: <repo>/configs/bright_expectations.yaml)",
    )
    p.add_argument("--revision", default=None, help="override the HF revision from the expectations file")
    p.add_argument("--block-size-kb", type=int, default=1024, help="HTTP Range block size in KiB")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI: run the preflight, write JSON + Markdown reports; MISMATCH -> exit 3."""
    args = _parse_args(argv)
    setup_logging(None, args.log_level)
    exp_path = args.expectations or project_root() / "configs" / "bright_expectations.yaml"
    exp = load_yaml_config(exp_path, BrightExpectations)
    if args.revision:
        exp.revision = args.revision
    report = run_preflight(exp, block_size=args.block_size_kb * 1024)
    out = Path(args.out)
    atomic_write_json(out / "bright_preflight.json", report)
    atomic_write_text(out / "bright_preflight.md", render_markdown(report))
    summary = [
        f"BRIGHT preflight: {report['status']} | events {report['totals']['n_events']} | "
        f"triplets {report['totals']['n_triplets']} | traffic {report['traffic_bytes'] / 1024**2:.1f} MiB",
        *[f"  MISMATCH {m}" for m in report["mismatches"]],
        *[f"  WARNING {w}" for w in report["warnings"]],
        f"  -> {out / 'bright_preflight.json'}",
    ]
    if report["mismatches"]:
        for line in summary:
            print(line)
        raise DataIntegrityError(
            f"BRIGHT on HF differs from {exp_path}: {report['mismatches']}",
            context={"mismatches": report["mismatches"]},
            status="MISMATCH",
        )
    return CliResult(status="OK", details={"totals": report["totals"], "warnings": report["warnings"]}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
