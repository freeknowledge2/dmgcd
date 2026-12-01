"""Stage 6 model card: rendered from JSON/CSV results only (``string.Template``), no default values, no "N/A".

:func:`card_fields` reads the result files of a package and returns ``(fields, sources)`` — the value of every
template field and the file it came from; :func:`render_model_card` fills ``templates/MODEL_CARD.template.md``
and raises :class:`ModelCardError` (exit 3) naming the field and its source file when a field is missing,
empty or a placeholder ("N/A", "-", "nan", ...).

Sections: model, intended use, out of scope, data (train / IID / OOD events from the tile manifest, ood_ext and the
reason it is restricted, exclusions from ``excluded.csv``, SAR sensors), evaluation (IID vs OOD mean ± SD, OOD per
event with CI, F1_r 3 px, component metrics with the note "komponent ≠ budynek", ECE before / after T, score drop
at shift 4 px, speckle L=1, haze 0.6), limitations generated from the data (event types absent from training,
OOD events below mean − 1 SD, GSD range, most frequent error tags, rarity of the "damaged" class, sensitivity of
the score to the SAR alignment), licenses (tables of ``LICENSES.md`` + track tag) and reproducibility.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dmgcd.errors import DataIntegrityError
from dmgcd.data.tables import read_parquet

__all__ = ["ModelCardError", "TEMPLATE", "CardInputs", "required_fields", "train_gsd_range", "card_fields", "render_model_card"]

TEMPLATE = Path(__file__).with_name("templates") / "MODEL_CARD.template.md"
PLACEHOLDERS = {"", "n/a", "na", "none", "nan", "-", "null", "todo", "tbd"}


class ModelCardError(DataIntegrityError):
    """A required model card field is missing or empty (exit code 3)."""


def required_fields(template: Path = TEMPLATE) -> list[str]:
    """Identifiers of the template (every one is required)."""
    return sorted(set(string.Template(template.read_text(encoding="utf-8")).get_identifiers()))


def render_model_card(fields: dict[str, Any], sources: dict[str, str] | None = None, template: Path = TEMPLATE) -> str:
    """Fill the template.

    Raises:
        ModelCardError: a field is missing, empty or a placeholder (message and context name the field and file).
    """
    sources = sources or {}
    for name in required_fields(template):
        value = fields.get(name)
        text = "" if value is None else str(value).strip()
        if text.lower() in PLACEHOLDERS or (isinstance(value, float) and math.isnan(value)):
            src = sources.get(name, "(no source recorded)")
            raise ModelCardError(f"model card field '{name}' is missing or empty (source: {src})", context={"field": name, "source": src})
    return string.Template(template.read_text(encoding="utf-8")).substitute({k: str(v) for k, v in fields.items()})


@dataclass
class CardInputs:
    """Everything the card is computed from (paths are read, nothing is assumed)."""

    package_name: str
    model: str
    run_name: str
    seed: int
    track_tag: str
    config_hash: str
    code_commit: str
    hardware: str
    decision: Path
    summary_seeds: Path
    per_event_ood: Path
    calibration: Path
    stress: list[Path]
    tag_summary: list[Path]
    licenses_md: Path
    manifest: Path
    splits_file: Path
    data_config: Path
    excluded: list[Path]
    precision_lock: Path
    tile_size: int = 512
    extra_sources: dict[str, str] = field(default_factory=dict)


def train_gsd_range(man: pd.DataFrame, tile_size: int) -> tuple[float, float]:
    """p5 / p95 of the ground sampling distance (m) of the train tiles (metric tile bounds / tile size).

    Raises:
        ModelCardError: no train tiles or no metric bounds in the manifest.
    """
    tr = man[man["split"] == "train"]
    if tr.empty or not {"tb_minx", "tb_maxx"} <= set(tr.columns):
        raise ModelCardError("manifest lacks train tiles with metric bounds (tb_minx/tb_maxx) for the GSD range", context={"field": "limitations"})
    gsd = (tr["tb_maxx"] - tr["tb_minx"]).to_numpy(dtype=float) / float(tile_size)
    p5, p95 = (float(x) for x in np.percentile(gsd, [5, 95]))
    return p5, p95


def _sha256(path: Path) -> str:
    from dmgcd.io_utils import sha256_file

    return sha256_file(path)


def _fmt(x: Any, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "brak danych"
    return f"{float(x):.{d}f}"


def _pm(mean: Any, sd: Any, n: int, d: int = 3) -> str:
    if n < 2 or sd is None or (isinstance(sd, float) and math.isnan(sd)):
        return f"{_fmt(mean, d)} (n={n}, bez SD)"
    return f"{_fmt(mean, d)} ± {_fmt(sd, d)}"


def _events_by_split(man: pd.DataFrame) -> dict[str, list[str]]:
    return {s: sorted(g["event"].astype(str).unique()) for s, g in man.groupby("split")}


def _eval_table(seeds: pd.DataFrame) -> str:
    metrics = [("score", "score"), ("F1_loc", "F1_loc"), ("F1_dmg", "F1_dmg"), ("F1_r3_building", "F1_r(3 px) bud."),
               ("component_F1_building", "F1 komponentów bud.")]
    rows = ["| split | " + " | ".join(m[1] for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for split in ("val_iid", "test_iid", "ood_test"):
        part = seeds[seeds["split"] == split]
        if part.empty:
            continue
        cells = []
        for key, _ in metrics:
            r = part[part["metric"] == key]
            if r.empty:
                raise ModelCardError(f"summary_seeds lacks metric {key} for {split}", context={"field": "eval_iid_ood", "metric": key})
            r = r.iloc[0]
            cells.append(_pm(r["mean"], r["sd"], int(r["n"])))
        rows.append(f"| {split} | " + " | ".join(cells) + " |")
    if len(rows) < 4:
        raise ModelCardError("summary_seeds lacks the IID / OOD splits", context={"field": "eval_iid_ood"})
    n = int(seeds["n"].max())
    return f"Model z {n} seedami (best.pt każdego seeda).\n\n" + "\n".join(rows)


def _ood_events(df: pd.DataFrame) -> tuple[str, list[str]]:
    rows = ["| zdarzenie | typ | kafle | score [95% CI] | F1_dmg | F1_r(3 px) bud. | F1 komponentów bud. |", "|---|---|---|---|---|---|---|"]
    for r in df.sort_values("event").itertuples():
        rows.append(f"| {r.event} | {r.event_type} | {int(r.n_tiles)} | {_fmt(r.score)} [{_fmt(r.score_ci_low)}, {_fmt(r.score_ci_high)}] | "
                    f"{_fmt(r.F1_dmg)} | {_fmt(r.F1_r3_building)} | {_fmt(r.component_F1_building)} |")
    scores = df["score"].to_numpy(dtype=float)
    mean, sd = float(scores.mean()), float(scores.std(ddof=1)) if len(scores) > 1 else float("nan")
    low = [f"{e} (score {s:.3f})" for e, s in zip(df["event"], scores) if not math.isnan(sd) and s < mean - sd]
    note = (f"zdarzenia OOD poniżej średnia − 1 SD (średnia {mean:.3f}, SD {sd:.3f}): {', '.join(low)}" if low else
            f"żadne zdarzenie OOD nie leży poniżej średnia − 1 SD (średnia {mean:.3f}, SD {sd:.3f}, {len(scores)} zdarzeń)")
    return "\n".join(rows), [note]


def _relaxed(seeds: pd.DataFrame) -> str:
    out = []
    for split in ("test_iid", "ood_test"):
        get = {m: seeds[(seeds["split"] == split) & (seeds["metric"] == m)].iloc[0] for m in ("F1_loc", "F1_r3_building", "component_F1_building")}
        out.append(f"- {split}: F1 lokalizacji ścisłe {_pm(get['F1_loc']['mean'], get['F1_loc']['sd'], int(get['F1_loc']['n']))}, "
                   f"z tolerancją 3 px {_pm(get['F1_r3_building']['mean'], get['F1_r3_building']['sd'], int(get['F1_r3_building']['n']))}, "
                   f"F1 komponentów (komponent ≠ budynek) {_pm(get['component_F1_building']['mean'], get['component_F1_building']['sd'], int(get['component_F1_building']['n']))}")
    return "\n".join(out)


def _calibration(cal: dict[str, Any], run: str) -> str:
    t = cal["temperature"]
    rows = [f"Run {run}: T_dmg = {t['T_dmg']:.3f}, T_loc = {t['T_loc']:.3f} (dopasowane na {t['fit_split']}).", "",
            "| split | ECE dmg przed → po | ECE loc przed → po | Brier dmg przed → po |", "|---|---|---|---|"]
    for split, m in cal["metrics"].items():
        tag = " (dopasowanie, in-sample)" if split == t["fit_split"] else ""
        rows.append(f"| {split}{tag} | {_fmt(m['dmg']['before']['ECE'])} → {_fmt(m['dmg']['after']['ECE'])} | "
                    f"{_fmt(m['loc']['before']['ECE'])} → {_fmt(m['loc']['after']['ECE'])} | "
                    f"{_fmt(m['dmg']['before']['Brier'])} → {_fmt(m['dmg']['after']['Brier'])} |")
    return "\n".join(rows)


def _stress(df: pd.DataFrame, model: str) -> tuple[str, str]:
    d = df[df["model"] == model]
    if d.empty:
        raise ModelCardError(f"stress.csv has no rows for model {model}", context={"field": "eval_stress", "model": model})
    rows = ["| split | czyste | shift 4 px | speckle L=1 | mgła α=0,6 | max |Δ| przy shift 1–8 px |", "|---|---|---|---|---|---|"]
    sens = []
    for split, g in d.groupby("split", sort=True):
        m = g.groupby(["family", "level"])["score"].mean()
        clean = float(m[("shift_px", 0.0)])
        shift = g[(g["family"] == "shift_px") & (g["level"] > 0)].groupby("level")["score"].mean()
        max_d = float((shift - clean).abs().max())
        seed_sd = g[(g["family"] == "shift_px") & (g["level"] == 0.0)]["score"].std(ddof=1)
        rows.append(f"| {split} | {clean:.3f} | {float(m[('shift_px', 4.0)]) - clean:+.3f} | {float(m[('speckle_looks', 1.0)]) - clean:+.3f} | "
                    f"{float(m[('haze_alpha', 0.6)]) - clean:+.3f} | {max_d:.3f} |")
        sd_txt = f"SD seedów {seed_sd:.3f}" if not math.isnan(seed_sd) else "jeden seed"
        sens.append(f"{split}: max |Δscore| przy przesunięciu SAR o 1–8 px = {max_d:.3f} ({sd_txt})")
    note = ("\n\nUwaga: trening widział speckle L ∈ [1, 4] (augmentacja), więc L=1 jest w rozkładzie treningowym; "
            "speckle i wzmocnienie są nakładane na wartości SAR po rozciągnięciu w dB, nie na liniową amplitudę.")
    limitation = ("Niska wrażliwość na wyrównanie SAR: " + "; ".join(sens) +
                  ". Klasy uszkodzeń mogą słabo zależeć od drobnej struktury obrazu SAR (hipoteza do sprawdzenia ablacją wejścia SAR).")
    return "\n".join(rows) + note, limitation


def _licenses_tables(md: str) -> str:
    """The "Datasety" and "Zdarzenia BRIGHT" tables of LICENSES.md."""
    out, keep = [], False
    for line in md.splitlines():
        if line.startswith("## "):
            keep = line.strip() in ("## Datasety", "## Zdarzenia BRIGHT")
            if keep:
                out.append("###" + line[2:])
            continue
        if keep:
            out.append(line)
    text = "\n".join(out).strip()
    if "|" not in text:
        raise ModelCardError("LICENSES.md has no 'Datasety' / 'Zdarzenia BRIGHT' tables", context={"field": "licenses_table"})
    return text


def card_fields(inp: CardInputs) -> tuple[dict[str, str], dict[str, str]]:
    """Values of all template fields and the file each one came from.

    Raises:
        ModelCardError: an input lacks what the card needs.
        FileNotFoundError: an input file is missing.
    """
    for p in [inp.decision, inp.summary_seeds, inp.per_event_ood, inp.calibration, inp.licenses_md, inp.manifest, inp.splits_file,
              inp.data_config, inp.precision_lock, *inp.stress, *inp.tag_summary, *inp.excluded]:
        if not Path(p).is_file():
            raise FileNotFoundError(f"model card input missing: {p}")
    src: dict[str, str] = {}
    f: dict[str, str] = {}

    def put(name: str, value: Any, source: Any) -> None:
        f[name] = value
        src[name] = str(source)

    decision = json.loads(Path(inp.decision).read_text(encoding="utf-8"))
    man = read_parquet(inp.manifest)
    data_cfg = yaml.safe_load(Path(inp.data_config).read_text(encoding="utf-8"))
    seeds = pd.read_csv(inp.summary_seeds)
    per_event = pd.read_csv(inp.per_event_ood)
    cal = json.loads(Path(inp.calibration).read_text(encoding="utf-8"))
    stress = pd.concat([pd.read_csv(p) for p in inp.stress], ignore_index=True)
    tags = pd.concat([pd.read_csv(p) for p in inp.tag_summary], ignore_index=True)
    lock = json.loads(Path(inp.precision_lock).read_text(encoding="utf-8"))

    put("package_name", inp.package_name, "dmgcd.package")
    put("model_name", inp.model, inp.decision)
    put("run_name", inp.run_name, "runs root (best val_iid seed)")
    put("seed", inp.seed, "runs root (best val_iid seed)")
    put("track_tag", inp.track_tag, "provenance.json")
    put("created", _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "clock")
    reasons = "; ".join(decision.get("reasons", []))
    put("decision_summary", f"wybrano {decision.get('decision')} (B przyjęty: {decision.get('b_accepted')}); {reasons}" if reasons else "", inp.decision)

    ev = _events_by_split(man)
    put("data_train_events", ", ".join(ev.get("train", [])), inp.manifest)
    put("data_iid_events", ", ".join(sorted(set(ev.get("val_iid", [])) | set(ev.get("test_iid", [])))), inp.manifest)
    put("data_ood_events", ", ".join(ev.get("ood_test", [])), inp.manifest)
    restricted = list(data_cfg.get("restricted_events", []))
    inc = bool(data_cfg.get("include_restricted", False))
    put("data_ood_ext", (f"{', '.join(restricted)} — research_ok=restricted w rejestrze licencji (sprzeczne źródła licencji optyki "
                         f"Maxar / Google Earth); include_restricted={inc}, więc {'kafelkowane osobno jako ood_ext' if inc else 'nieużywane'}")
        if restricted else "", inp.data_config)
    exc = pd.concat([pd.read_csv(p) for p in inp.excluded], ignore_index=True) if inp.excluded else pd.DataFrame()
    if exc.empty:
        exc_txt = f"brak wykluczonych obrazów w {', '.join(str(p) for p in inp.excluded)}"
    else:
        col = "reason" if "reason" in exc.columns else exc.columns[-1]
        exc_txt = f"{len(exc)} obraz(ów): " + ", ".join(f"{k} {v}" for k, v in exc[col].astype(str).value_counts().items())
    put("excluded_summary", exc_txt, ";".join(str(p) for p in inp.excluded))

    put("eval_iid_ood", _eval_table(seeds), inp.summary_seeds)
    table, low_events = _ood_events(per_event)
    put("eval_ood_events", table, inp.per_event_ood)
    put("eval_relaxed_component", _relaxed(seeds), inp.summary_seeds)
    put("eval_calibration", _calibration(cal, inp.run_name), inp.calibration)
    stress_txt, sar_limitation = _stress(stress, inp.model)
    put("eval_stress", stress_txt, ";".join(str(p) for p in inp.stress))

    # limitations
    lim = []
    types = data_cfg.get("event_types", {})
    train_types = {types.get(e) for e in ev.get("train", [])}
    absent = sorted({t for e, t in types.items() if t not in train_types})
    if absent:
        per_t = {t: sorted(e for e, tt in types.items() if tt == t) for t in absent}
        lim.append("Typy zdarzeń nieobecne w treningu: " + "; ".join(f"{t} ({', '.join(es)})" for t, es in per_t.items())
                   + ("" if inc else " — zdarzenia R-ext wyłączone (include_restricted=false)"))
    else:
        lim.append("Wszystkie typy zdarzeń z konfiguracji są obecne w treningu.")
    lim += [low_events[0][0].upper() + low_events[0][1:]]
    tr = man[man["split"] == "train"]
    p5, p95 = train_gsd_range(man, inp.tile_size)
    lim.append(f"Zakres GSD danych treningowych (p5–p95): {p5:.2f}–{p95:.2f} m; poza [0,8·p5, 1,25·p95] infer ostrzega.")
    tag_cols = [c for c in tags.columns if c not in ("event", "n_tiles")]
    totals = tags[tag_cols].sum().sort_values(ascending=False)
    top = [f"{t} ({int(v)})" for t, v in totals.items() if v > 0][:3]
    lim.append("Najczęstsze tagi błędów w galerii: " + (", ".join(top) if top else "żaden tag nie wystąpił")
               + f" (na {int(tags['n_tiles'].sum())} kafli galerii).")
    px = {k: float(tr[f"px_{k}"].sum()) for k in (1, 2, 3)}
    share = px[2] / sum(px.values()) if sum(px.values()) else float("nan")
    lim.append(f"Klasa „uszkodzony” to {share:.1%} pikseli budynków w treningu"
               + (" (po wykluczeniu R-ext)" if not inc else "") + "; F1 tej klasy jest niski i niestabilny między seedami.")
    lim.append(sar_limitation)
    put("limitations", "\n".join(f"- {x}" for x in lim), f"{inp.manifest};{inp.data_config};{inp.per_event_ood};{';'.join(map(str, inp.tag_summary))}")
    put("licenses_table", _licenses_tables(Path(inp.licenses_md).read_text(encoding="utf-8")), inp.licenses_md)
    put("config_hash", inp.config_hash, "final_report.json")
    put("code_commit", inp.code_commit, "--code-commit / git")
    put("splits_sha256", _sha256(Path(inp.splits_file)), inp.splits_file)
    put("manifest_sha256", _sha256(Path(inp.manifest)), inp.manifest)
    put("precision", f"{lock['amp_dtype']} (autocast + GradScaler; lock z {lock['decided_at']}, {lock['torch']})", inp.precision_lock)
    put("hardware", inp.hardware, "--hardware")
    for k, v in inp.extra_sources.items():
        src[k] = v
    return f, src
