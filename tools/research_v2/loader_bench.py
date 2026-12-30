"""Data-loader throughput of the raw BRIGHT reader with the official training augmentation (Phase 01B).

``python tools/research_v2/loader_bench.py --data-root BRIGHT --split-list train_set.txt --workers 0 2 3 4 --n 256
--out <dir>``. Measures samples/s of decode + crop + flips + rot90 + collate (batch 8, crop 640) for each worker count,
so the campaign plan can check whether 4 Kaggle CPUs feed 2x T4 (needed: >= the GPU samples/s from microbench_t4).
CPU only; writes ``loader_bench.json`` atomically.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from torch.utils.data import DataLoader

from dmgcd.errors import CliResult, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.v2.data import BrightRawDataset, read_id_list


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--split-list", type=Path, required=True)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 2, 3, 4])
    ap.add_argument("--n", type=int, default=256, help="samples per measurement")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=640)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="loader_bench")
def main(argv: list[str] | None = None) -> CliResult:
    """Time ``n`` augmented samples per worker count."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    ids = read_id_list(a.split_list)
    from dmgcd.v2.packed import exists

    ids = [i for i in ids if exists(a.data_root, f"target/{i}_building_damage.tif")]  # loose or ZIP-packed layout
    ds = BrightRawDataset(a.data_root, (ids * (a.n // max(len(ids), 1) + 1))[: a.n], train=True, crop=a.crop, seed=0)
    rows = []
    for w in a.workers:
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=w, persistent_workers=False)
        t0 = time.perf_counter()
        n = sum(int(b["mask"].shape[0]) for b in loader)
        dt = time.perf_counter() - t0
        rows.append({"workers": w, "samples": n, "seconds": round(dt, 3), "samples_per_s": round(n / dt, 3)})
    res = {"n_ids_available": len(ids), "crop": a.crop, "batch": a.batch, "rows": rows}
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(a.out / "loader_bench.json", res)
    return CliResult(details=res, summary=[f"workers {r['workers']}: {r['samples_per_s']} samples/s" for r in rows])


if __name__ == "__main__":
    raise SystemExit(main())
