"""Reproduce the exploratory event comparisons from the archived G1 and G2 summaries."""

import csv
import hashlib
import json
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import product
from math import fsum, isclose
from pathlib import Path
from statistics import mean
from typing import Any


def check(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"Archived summaries disagree: {label}")


Mask = Sequence[bool]
Statistic = Callable[[Mask, int | None], float | Fraction]


def exact(names: list[str], contrast: Statistic) -> dict[str, Any]:
    """Two-sided tail, counting ties. A swap exchanges both arms for one event."""
    n = len(names)
    observed = contrast([False] * n, None)
    stats = [contrast(mask, None) for mask in product([False, True], repeat=n)]
    tail = sum(abs(v) >= abs(observed) for v in stats)
    return dict(
        delta=float(observed),
        extreme=tail,
        total=len(stats),
        p=tail / len(stats),
        omit_one={e: float(contrast([False] * n, i)) for i, e in enumerate(names)},
    )


def run(root: Path) -> dict[str, Any]:
    """Read and cross-check six files without fitting a model or changing a decision."""
    digests = {}

    def read(rel: str) -> str:
        data = (root / "results" / rel).read_bytes()
        digests[rel] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    g1 = json.loads(read("g1/decision.json"))
    check(g1["checkpoint"] == "last", "G1 checkpoint")
    rows = list(csv.DictReader(read("g0/g0_with_optical/g0_per_event.csv").splitlines()))
    runs = [f"{arm}_s{s}" for s in (0, 1) for arm in ("A_r34", "A_optical_only")]
    tests, support = {}, {}
    for split in ("test_iid", "ood_test"):
        for metric, field in [
            ("F1_any_damage", "px_gt_any_damage"),
            ("F1_destroyed", "px_gt_destroyed"),
        ]:
            grouped = {}
            for r in rows:
                if r["checkpoint"] != "last" or r["split"] != split or r["run"] not in runs:
                    continue
                event = r["event"]
                cells = grouped.setdefault(event, {})
                check(r["run"] not in cells, f"duplicate row: {event}")
                cells[r["run"]] = r
            diffs = {}
            for e, cells in sorted(grouped.items()):
                check(set(cells) == set(runs), e)
                counts = {float(c[field]) for c in cells.values()}
                check(len(counts) == 1, f"support mismatch: {e}")
                if counts.pop() < 10000:
                    continue
                values = [float(cells[r][metric]) for r in runs]
                check(all(0 <= v <= 1 for v in values), e)
                diffs[e] = mean([values[0] - values[1], values[2] - values[3]])
            ref = g1["bootstrap"][split][metric]
            check(sorted(diffs) == sorted(ref["events"]), f"{split} {metric} event list")
            for e, v in diffs.items():
                check(isclose(v, ref["per_event_diff"][e], abs_tol=1e-10), e)
            check(isclose(mean(diffs.values()), ref["diff"], abs_tol=1e-10), metric)
            support[split + "_" + metric] = diffs
            if metric == "F1_any_damage":

                def contrast(mask: Mask, omit: int | None, values=tuple(diffs.values())) -> float:
                    terms = [
                        (-v if swap else v) for i, (v, swap) in enumerate(zip(values, mask)) if i != omit
                    ]
                    return fsum(terms) / len(terms)

                tests[split] = exact(list(diffs), contrast)

    # G2 uses pooled IoU. Never average per-event IoUs for the decision statistic.
    rounds = []
    for j, name in enumerate(("A_official_s0", "A_official_sar_none_s0")):
        ref = json.loads(read(f"g2/decision_round{j}/decision.json"))
        check(ref["checkpoint"] == "last" and ref["run"].endswith("/" + name), name)
        obj = json.loads(read(f"g2/runs/{name}/eval_summary_last.json"))["test_iid"]
        events = obj["per_event"]
        check(len(events) == 11 and sum(v["n_raw"] for v in events.values()) == 697, name)
        matrices = {e: v["confusion"] for e, v in events.items()}
        for c in matrices.values():
            check(
                len(c) == 4
                and all(len(row) == 4 and all(type(v) is int and v >= 0 for v in row) for row in c),
                name,
            )
        full = [[sum(c[a][b] for c in matrices.values()) for b in range(4)] for a in range(4)]
        check(full == obj["global"]["confusion"], name + " global counts")
        check(
            isclose(
                float(iou([counts2(full)])),
                ref["metrics"]["IoU_damaged"],
                abs_tol=1e-10,
            ),
            name,
        )
        rounds.append(matrices)
    names = sorted(rounds[0])
    check(names == sorted(rounds[1]), "G2 event list")
    for e in names:
        check(
            list(map(sum, rounds[0][e])) == list(map(sum, rounds[1][e])),
            e + " ground truth",
        )
    pairs = [[counts2(r[e]) for r in rounds] for e in names]

    def pooled(mask: Mask, omit: int | None = None) -> list[Fraction]:
        return [
            iou([pair[j ^ swap] for i, (pair, swap) in enumerate(zip(pairs, mask)) if i != omit])
            for j in (0, 1)
        ]

    def difference(mask: Mask, omit: int | None) -> Fraction:
        a, b = pooled(mask, omit)
        return b - a

    tests["G2"] = exact(names, difference)
    tests["G2"]["iou"] = list(map(float, pooled([False] * len(names))))
    tests["G2"]["iou_omit_one"] = {
        e: list(map(float, pooled([False] * len(names), i))) for i, e in enumerate(names)
    }
    # Holm correction across just these three exploratory comparisons.
    previous = 0
    for rank, test in enumerate(sorted(tests.values(), key=lambda t: t["p"])):
        previous = min(1.0, max(previous, (len(tests) - rank) * test["p"]))
        test["p_holm"] = previous
    return dict(tests=tests, G1_event_differences=support, sha256=digests)


def counts2(c: list[list[int]]) -> tuple[int, int]:
    """True positives and union for damaged (index 2)."""
    return c[2][2], sum(c[2]) + sum(row[2] for row in c) - c[2][2]


def iou(pairs: Sequence[tuple[int, int]]) -> Fraction:
    return Fraction(sum(v[0] for v in pairs), sum(v[1] for v in pairs))


def test_event_comparisons() -> None:
    """Check the two-sided tails, all assignments, effect sizes and Holm adjustment."""
    result = run(Path(__file__).resolve().parents[1])
    print(json.dumps(result, indent=2, allow_nan=False))
    expected = {
        "test_iid": (0.14115, 4, 16, 0.75),
        "ood_test": (0.00846, 8, 8, 1.0),
        "G2": (0.00457, 1900, 2048, 1.0),
    }
    for key, (delta, tail, n, adjusted) in expected.items():
        record = result["tests"][key]
        assert round(record["delta"], 5) == delta
        assert (record["extreme"], record["total"]) == (tail, n)
        assert record["p"] == tail / n
        assert record["p_holm"] == adjusted
    assert round(result["tests"]["test_iid"]["omit_one"]["la_palma-volcano"], 5) == 0.01410
    assert [round(v, 5) for v in result["tests"]["G2"]["iou_omit_one"]["turkey-earthquake"]] == [
        0.28331,
        0.27208,
    ]


def test_two_sided_tail_includes_ties() -> None:
    """Even three concordant effects give a minimum two-sided p of 2/8."""

    def statistic(mask: Mask, omit: int | None) -> float:
        return sum(-1.0 if flip else 1.0 for i, flip in enumerate(mask) if i != omit)

    assert exact(["a", "b", "c"], statistic)["p"] == 0.25
    assert exact(["a", "b", "c"], lambda mask, omit: 0.0)["p"] == 1.0
