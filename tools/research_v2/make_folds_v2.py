"""Draw the protocol 2.0 event folds from a composition table (Phase 01, P01-2). CPU only, deterministic.

``python tools/research_v2/make_folds_v2.py --composition <composition.csv> --out <dir> [--seed 20261216]
[--design nested|shared] [--n-a 3] [--n-b 3] [--min-components 50]``

Writes ``folds_v2.json`` (rule, seed, sha256 of the input, number of valid partitions, T/A/B and access notes).
The seed and rule must be registered in the protocol before the script is run on the real composition table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dmgcd.access_lock import file_sha256
from dmgcd.errors import CliResult, cli_entry
from dmgcd.folds_v2 import FoldRule, assign_folds, read_composition
from dmgcd.io_utils import atomic_write_json


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--composition", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--design", choices=("nested", "shared"), default="nested")
    ap.add_argument("--n-a", type=int, default=3)
    ap.add_argument("--n-b", type=int, default=3)
    ap.add_argument("--min-components", type=int, default=50)
    return ap.parse_args(argv)


@cli_entry("out", command="make_folds_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Validate the composition, draw the folds and write folds_v2.json."""
    args = _parse(list(sys.argv[1:] if argv is None else argv))
    events = read_composition(args.composition)
    rule = FoldRule(n_a=args.n_a, n_b=args.n_b, design=args.design, min_components=args.min_components, seed=args.seed)
    rec = assign_folds(events, rule, composition_sha256=file_sha256(args.composition))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "folds_v2.json", rec)
    return CliResult(status="OK", details={"A": rec["A"], "B": rec["B"], "n_valid": rec["n_valid_partitions"]},
                     summary=[f"T={rec['T']}", f"A={rec['A']}", f"B={rec['B']}", f"valid partitions={rec['n_valid_partitions']}"])


if __name__ == "__main__":
    raise SystemExit(main())
