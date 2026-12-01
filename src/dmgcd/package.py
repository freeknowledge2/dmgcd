"""Stage 6 packaging: the selected model as a self-describing, checksummed artifact (+ zip).

``python -m dmgcd.package --decision results/decision.json --runs-root <dir> --out artifacts [--track research|commercial]
--eval-dir <stage5 eval> --calibration-dir <stage5 calibration> --stress <csv,...> --gallery-dir <stage5 gallery>
--results-table <csv> [--code-commit <sha>] [--tiles-root <dir>]``

* Model = ``decision.json["decision"]``; the seed is the run ``<model>_s<seed>`` with the highest val_iid score
  (``final_report.json`` ``best_metric`` with ``best_split == "val_iid"``; only val_iid keys are read, never
  ood_test).
* License track: from the run's ``provenance.json`` -> ``validate_track(track, sources, purpose="package")``;
  ``--track commercial`` with any source ``commercial_ok != true`` or ``gt_provenance: pending`` ->
  LicenseTrackError (4). Default track = the run's config. Name ``dmgcd-<model>-<R-noncommercial|C-commercial>-<YYYYMMDD>``.
* Contents: ``model_fp16.pt`` (state_dict ``.half()``), ``model_meta.json`` (model, config, config_hash, code
  version, torch / timm, class map, τ, temperature, tile, GSD p5 / p95 of the train tiles, normalisation,
  bldg_prior, track), ``norm_stats.json``, ``splits_bright.yaml`` + ``manifest_sha256.json``, ``precision.lock.json``,
  ``provenance.json``, ``metrics/`` (results table, decision, evaluation of the selected run and seed summaries,
  calibration, stress, gallery tags), ``LICENSES.md``, ``MODEL_CARD.md``, ``requirements-infer.txt``, ``INFER.md``,
  ``SHA256SUMS``.
* ``require_free_gb`` before the zip; verification after zipping: extraction to a temporary directory, checksums,
  model load, forward pass on zeros 1 x 512² (CPU) -> output shapes; any failure -> QualityGateError (8).

Exit codes: 0 OK, 3 data / model card, 4 license, 5 disk, 6 runs / checkpoint, 8 verification failed, 1 other.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch

from dmgcd import __version__
from dmgcd.checkpoint import load_checkpoint
from dmgcd.data.tables import read_parquet
from dmgcd.disk import dir_size_gb, require_free_gb
from dmgcd.errors import CliResult, ConfigMismatchError, QualityGateError, ResumeError, cli_entry
from dmgcd.inference import parse_run_name
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.licenses import validate_track
from dmgcd.logging_utils import setup_logging
from dmgcd.model_card import CardInputs, ModelCardError, card_fields, render_model_card, train_gsd_range
from dmgcd.platform_utils import project_root

__all__ = ["CLASS_MAP", "TRACK_TAGS", "select_seed", "track_tag", "build_package", "verify_zip", "main"]

log = logging.getLogger(__name__)

CLASS_MAP = {"0": "background", "1": "intact", "2": "damaged", "3": "destroyed", "255": "nodata"}
TRACK_TAGS = {"research": "R-noncommercial", "commercial": "C-commercial"}
TAU = 0.5

INFER_MD = """# Inferencja: {name}

```
pip install -r requirements-infer.txt   # + torch (CPU lub CUDA) instalowany osobno
python -m dmgcd.infer --pre pre.tif --post post.tif --artifact {name} --out wynik --write-probs --vectorize
```

- Wejście: optyka pre (>= 3 pasma, RGB) i SAR post (1 pasmo) jako GeoTIFF; post jest reprojekcjonowany na siatkę pre.
- GSD treningowe (p5–p95): {gsd_p5:.2f}–{gsd_p95:.2f} m; poza [0,8·p5, 1,25·p95] infer ostrzega (`--resample-to-gsd M`).
- Wyjście: `damage_class.tif` (0 tło, 1 nienaruszony, 2 uszkodzony, 3 zniszczony, 255 brak danych), opcjonalnie
  `prob_*.tif` (0–254 = prawdopodobieństwo × 254, 255 brak danych), `components.geojson` (komponent ≠ budynek), `summary.json`.
- Temperatura z kalibracji jest stosowana domyślnie (`--no-temperature` wyłącza). TTA niezalecane (SAR nie jest symetryczny).
- Tor licencyjny: **{track}** — wagi dziedziczą licencje NC danych treningowych; patrz `LICENSES.md` i `MODEL_CARD.md`.
- Wynik wymaga weryfikacji człowieka; nie służy do autonomicznych decyzji ani wskazywania celów.
"""


def select_seed(runs_root: Path, model: str) -> tuple[Path, int, float]:
    """``(run_dir, seed, val_iid score)`` of the run of ``model`` with the highest val_iid ``best_metric``.

    Only ``final_report.json["best_metric"]`` is read, and only when ``best_split == "val_iid"`` (ood_test never
    takes part in the choice).

    Raises:
        ResumeError: no completed run of ``model`` with a val_iid selection.
    """
    cands = []
    for d in sorted(Path(runs_root).iterdir()) if Path(runs_root).is_dir() else []:
        name, seed = parse_run_name(d.name)
        fr = d / "final_report.json"
        if name != model or seed is None or not fr.is_file():
            continue
        rep = json.loads(fr.read_text(encoding="utf-8"))
        if rep.get("best_split") != "val_iid" or rep.get("status") != "completed":
            log.warning("%s skipped: status %s, best_split %s", d.name, rep.get("status"), rep.get("best_split"))
            continue
        assert rep["best_split"] == "val_iid"  # the selection key is a val_iid score, never ood_test
        cands.append((float(rep["best_metric"]), -seed, d, seed))
    if not cands:
        raise ResumeError(f"no completed run {model}_s<seed> with best_split val_iid in {runs_root}", context={"runs_root": str(runs_root), "model": model})
    score, _, d, seed = max(cands)
    return d, seed, score


def track_tag(track: str) -> str:
    """``R-noncommercial`` / ``C-commercial``."""
    if track not in TRACK_TAGS:
        raise ConfigMismatchError(f"track must be research or commercial, got {track!r}", context={"track": track})
    return TRACK_TAGS[track]


def _code_commit(arg: str | None) -> str:
    if arg:
        return arg
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=project_root(), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigMismatchError(f"no --code-commit and git is not usable ({exc})", context={}) from exc
    if out.returncode != 0 or not out.stdout.strip():
        raise ConfigMismatchError("no --code-commit and no git repository: pass --code-commit <sha>", context={"stderr": out.stderr[-300:]})
    return out.stdout.strip()


def _hardware(lock: dict[str, Any]) -> str:
    cap = ".".join(str(c) for c in lock.get("capability", []))
    return f"{lock['gpu']} (sm {cap}), platforma {lock['platform']}, {lock['torch']}"


def _copy(src: Path, dst: Path) -> None:
    if not Path(src).is_file():
        raise FileNotFoundError(f"package input missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _sha256sums(root: Path) -> str:
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    return "\n".join(lines) + "\n"


def verify_zip(zip_path: Path, name: str) -> dict[str, Any]:
    """Extract, check ``SHA256SUMS``, load the model and run zeros 1 x 512² on the CPU.

    Raises:
        QualityGateError: any step fails (exit 8).
    """
    from dmgcd.infer import load_artifact

    with tempfile.TemporaryDirectory(prefix="dmgcd_verify_") as tmp:
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp)
            root = Path(tmp) / name
            bad = []
            for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                digest, rel = line.split("  ", 1)
                if sha256_file(root / rel) != digest:
                    bad.append(rel)
            if bad:
                raise QualityGateError(f"checksum mismatch after unpacking: {bad[:5]}", context={"files": bad})
            art = load_artifact(root, "cpu")
            tile = int(art.meta["tile"])
            with torch.inference_mode():
                out = art.model(torch.zeros(1, 3, tile, tile), torch.zeros(1, 1, tile, tile))
            shapes = {k: list(v.shape) for k, v in out.items()}
            if shapes.get("loc") != [1, 1, tile, tile] or shapes.get("dmg") != [1, 3, tile, tile]:
                raise QualityGateError(f"forward on zeros gave shapes {shapes}", context={"shapes": shapes})
            return {"checksums": "OK", "shapes": shapes, "n_files": sum(1 for p in root.rglob("*") if p.is_file())}
        except QualityGateError:
            raise
        except Exception as exc:
            raise QualityGateError(f"package verification failed: {type(exc).__name__}: {exc}", context={"zip": str(zip_path)}) from exc


def build_package(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble, zip and verify the package (see the module docstring)."""
    decision = json.loads(Path(args.decision).read_text(encoding="utf-8"))
    model = str(decision["decision"])
    run_dir, seed, val_score = select_seed(Path(args.runs_root), model)
    ck = load_checkpoint(run_dir / "best.pt", map_location="cpu")
    if ck.get("best_split") != "val_iid":
        raise ResumeError(f"{run_dir / 'best.pt'}: best_split {ck.get('best_split')!r}, expected val_iid", context={"run": str(run_dir)})
    cfg = dict(ck["config"])
    if args.tiles_root is not None:
        cfg["tiles_root"] = str(args.tiles_root)
    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    track = args.track or cfg.get("track") or prov.get("track")
    validate_track(track, list(prov["sources"]), purpose="package")
    tag = track_tag(track)
    name = f"dmgcd-{model}-{tag}-{_dt.datetime.now(_dt.timezone.utc):%Y%m%d}"
    out = Path(args.out)
    pkg = out / name
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    tiles = Path(cfg["tiles_root"])
    manifest = Path(cfg["manifest"]) if cfg.get("manifest") else tiles / "manifest_tiles.parquet"
    splits = Path(cfg["splits_file"]) if cfg.get("splits_file") else tiles / "meta" / "splits_bright.yaml"
    stats = Path(cfg["stats"]) if cfg.get("stats") else tiles / "stats.json"
    final = json.loads((run_dir / "final_report.json").read_text(encoding="utf-8"))
    derived = json.loads((run_dir / "derived.json").read_text(encoding="utf-8"))
    temperature = json.loads((Path(args.calibration_dir) / run_dir.name / "temperature.json").read_text(encoding="utf-8"))
    lock_path = project_root() / "configs" / "precision.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    commit = _code_commit(args.code_commit)
    tile = int(args.tile)
    man = read_parquet(manifest)
    gsd_p5, gsd_p95 = train_gsd_range(man, tile)

    state = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    torch.save(state, pkg / "model_fp16.pt")
    import timm

    meta = {"name": name, "model": model, "architecture": cfg.get("model"), "encoder": cfg.get("encoder"), "run": run_dir.name, "seed": seed,
            "step": int(ck["step"]), "val_iid_score": val_score, "config": cfg, "config_hash": final.get("config_hash"),
            "code_version": {"commit": commit, "dmgcd": __version__}, "torch": torch.__version__, "timm": timm.__version__,
            "class_map": CLASS_MAP, "tau": TAU, "temperature": {"T_dmg": temperature["T_dmg"], "T_loc": temperature["T_loc"],
            "fit_split": temperature.get("fit_split")}, "tile": tile, "gsd_m": {"p5": gsd_p5, "p95": gsd_p95},
            "normalization": {"functions": "dmgcd.data.preprocess.normalize_optical / normalize_sar (global percentiles per scene)",
                              "stats": "norm_stats.json", "use_imagenet_norm": bool(cfg.get("pretrained"))},
            "bldg_prior": float(derived["bldg_prior"]), "track": track, "track_tag": tag, "weights_dtype": "float16",
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    atomic_write_json(pkg / "model_meta.json", meta)
    atomic_write_json(pkg / "norm_stats.json", {"stats": json.loads(stats.read_text(encoding="utf-8")), "use_imagenet_norm": bool(cfg.get("pretrained"))})
    _copy(splits, pkg / "splits_bright.yaml")
    atomic_write_json(pkg / "manifest_sha256.json", {"manifest_tiles.parquet": sha256_file(manifest), "splits_bright.yaml": sha256_file(splits)})
    _copy(lock_path, pkg / "precision.lock.json")
    _copy(run_dir / "provenance.json", pkg / "provenance.json")

    m = pkg / "metrics"
    _copy(Path(args.results_table), m / "results_table.csv")
    _copy(Path(args.decision), m / "decision.json")
    ev = Path(args.eval_dir)
    _copy(ev / model / "summary_seeds.csv", m / "eval" / model / "summary_seeds.csv")
    if (ev / model / "summary_seeds_last.csv").is_file():
        _copy(ev / model / "summary_seeds_last.csv", m / "eval" / model / "summary_seeds_last.csv")
    for split in ("val_iid", "test_iid", "ood_test"):
        for fname in ("metrics_global.json", "metrics_per_event.csv", "metrics_per_type.csv", "component_confusion.csv"):
            f = ev / run_dir.name / split / fname
            if f.is_file():
                _copy(f, m / "eval" / run_dir.name / split / fname)
    cal_dir = Path(args.calibration_dir) / run_dir.name
    for fname in ("temperature.json", "calibration.json"):
        _copy(cal_dir / fname, m / "calibration" / run_dir.name / fname)
    stress_files = [Path(s) for s in str(args.stress).split(",") if s.strip()]
    for i, s in enumerate(stress_files):
        _copy(s, m / "stress" / f"stress_{i}_{s.parent.name}.csv")
    gal = Path(args.gallery_dir)
    tags = sorted(p for p in gal.rglob("tag_summary.csv") if parse_run_name(p.relative_to(gal).parts[0])[0] == model)
    if not tags:
        raise ModelCardError(f"no gallery tag_summary.csv of model {model} under {gal}", context={"field": "limitations", "source": str(gal)})
    for p in tags:
        _copy(p, m / "gallery" / p.relative_to(gal))
    excluded = [p for p in (tiles / "excluded.csv", tiles / "meta" / "excluded.csv") if p.is_file()]
    if not excluded:
        raise ModelCardError(f"no excluded.csv in {tiles} or {tiles / 'meta'}", context={"field": "excluded_summary", "source": str(tiles)})
    licenses = Path(args.licenses)
    _copy(licenses, pkg / "LICENSES.md")
    _copy(project_root() / "requirements-infer.txt", pkg / "requirements-infer.txt")

    inputs = CardInputs(package_name=name, model=model, run_name=run_dir.name, seed=seed, track_tag=tag, config_hash=str(final.get("config_hash")),
                        code_commit=commit, hardware=_hardware(lock), decision=Path(args.decision), summary_seeds=ev / model / "summary_seeds.csv",
                        per_event_ood=ev / run_dir.name / "ood_test" / "metrics_per_event.csv", calibration=cal_dir / "calibration.json",
                        stress=stress_files, tag_summary=tags, licenses_md=licenses, manifest=manifest, splits_file=splits,
                        data_config=Path(args.data_config), excluded=excluded, precision_lock=lock_path, tile_size=tile)
    fields, sources = card_fields(inputs)
    atomic_write_text(pkg / "MODEL_CARD.md", render_model_card(fields, sources))
    atomic_write_text(pkg / "INFER.md", INFER_MD.format(name=name, gsd_p5=gsd_p5, gsd_p95=gsd_p95, track=tag))
    atomic_write_text(pkg / "SHA256SUMS", _sha256sums(pkg))

    size = dir_size_gb(pkg)
    require_free_gb(out, size + 0.5)
    zip_path = out / f"{name}.zip"
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                zf.write(p, Path(name) / p.relative_to(pkg))
    tmp_zip.replace(zip_path)
    ver = verify_zip(zip_path, name)
    return {"name": name, "model": model, "run": run_dir.name, "seed": seed, "val_iid_score": val_score, "track": track, "track_tag": tag,
            "package_dir": str(pkg), "zip": str(zip_path), "zip_sha256": sha256_file(zip_path), "size_GB": round(size, 4),
            "verification": ver}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.package", description=__doc__.splitlines()[0])
    p.add_argument("--decision", type=Path, required=True)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--track", choices=("research", "commercial"), default=None)
    p.add_argument("--results-table", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--calibration-dir", type=Path, required=True)
    p.add_argument("--stress", required=True, help="comma-separated stress.csv files")
    p.add_argument("--gallery-dir", type=Path, required=True)
    p.add_argument("--data-config", type=Path, default=Path("configs/data_bright.yaml"))
    p.add_argument("--licenses", type=Path, default=Path("LICENSES.md"))
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--code-commit", default=None)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="package")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    setup_logging(Path(args.out), args.log_level)
    res = build_package(args)
    summary = [f"package {res['name']}: run {res['run']} (val_iid {res['val_iid_score']:.4f}), {res['size_GB']} GB, track {res['track_tag']}",
               f"  zip {res['zip']} sha256 {res['zip_sha256'][:16]}…, verification {res['verification']['checksums']}, shapes {res['verification']['shapes']}"]
    return CliResult(status="OK", details=res, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
