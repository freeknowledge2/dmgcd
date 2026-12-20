"""dmgcd.data.official_split: pinned official BRIGHT standard-ML lists and the relabelled tile manifest (no torch)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from dmgcd.data.official_split import DEFAULT_LISTS, LIST_TO_SPLIT, load_official_lists, main, official_manifest
from dmgcd.errors import DataIntegrityError, DataLeakError

REPO = Path(__file__).resolve().parents[1]
LISTS = REPO / DEFAULT_LISTS


def test_pinned_lists_load_with_counts_and_no_overlap() -> None:
    lists = load_official_lists(LISTS)
    assert {k: len(v) for k, v in lists.items()} == {"train": 2918, "val_iid": 450, "test_iid": 878}
    assert sum(map(len, lists.values())) == 4246  # every BRIGHT triplet in exactly one list
    assert set(LIST_TO_SPLIT.values()) == set(lists)
    events = {r.rsplit("_", 1)[0] for ids in lists.values() for r in ids}
    assert len(events) == 14 and {"bata-explosion", "noto-earthquake", "marshall-wildfire"} <= events


def _copy(tmp_path: Path) -> Path:
    d = tmp_path / "lists"
    shutil.copytree(LISTS, d)
    return d


def test_crlf_diagnostic_keeps_strict_checksum(tmp_path: Path) -> None:
    """Explain a stale Windows checkout without accepting changed file bytes."""
    d = _copy(tmp_path)
    test = d / "test_set.txt"
    test.write_bytes(test.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    with pytest.raises(DataIntegrityError, match="CRLF"):
        load_official_lists(d)


def test_same_split_duplicate_is_rejected(tmp_path: Path) -> None:
    """An ID repeated within one list would inflate the sample count."""
    d = _copy(tmp_path)
    test = d / "test_set.txt"
    test.write_bytes(test.read_bytes() + b"\n" + test.read_bytes().splitlines()[0])
    with pytest.raises(DataLeakError, match="duplicate raw ID"):
        load_official_lists(d, verify=False)


def test_tampered_list_fails_checksum_and_overlap_is_a_leak(tmp_path: Path) -> None:
    d = _copy(tmp_path)
    with (d / "test_set.txt").open("a", encoding="utf-8") as f:
        f.write("\nbata-explosion_00099999")
    with pytest.raises(DataIntegrityError):
        load_official_lists(d)
    d2 = _copy(tmp_path / "b")
    first_train = (d2 / "train_set.txt").read_text(encoding="utf-8").splitlines()[0]
    (d2 / "test_set.txt").write_text((d2 / "test_set.txt").read_text(encoding="utf-8") + "\n" + first_train, encoding="utf-8")
    with pytest.raises(DataLeakError):
        load_official_lists(d2, verify=False)
    (d2 / "val_set.txt").unlink()
    with pytest.raises(DataIntegrityError):
        load_official_lists(d2, verify=False)


LISTS_SMALL = {"train": ["a-x_1", "a-x_2", "b-y_1"], "val_iid": ["a-x_3"], "test_iid": ["b-y_2", "c-z_1"]}


def _manifest(raws: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for raw, ev, split in raws:
        for t in range(2):
            rows.append({"tile_id": f"{raw}_t{t}", "raw_id": raw, "event": ev, "split": split})
    return pd.DataFrame(rows)


def test_relabel_keeps_old_split_and_reports_coverage() -> None:
    man = _manifest([("a-x_1", "a-x", "train"), ("a-x_2", "a-x", "test_iid"), ("a-x_3", "a-x", "ood_test"),
                     ("b-y_1", "b-y", "val_iid"), ("b-y_2", "b-y", "train"), ("a-x_9", "a-x", "train")])
    df, rep = official_manifest(man, LISTS_SMALL, min_coverage=0.9)
    split = dict(zip(df["raw_id"], df["split"]))
    assert split == {"a-x_1": "train", "a-x_2": "train", "a-x_3": "val_iid", "b-y_1": "train", "b-y_2": "test_iid", "a-x_9": "discard"}
    assert list(df["split_dmgcd"]) == list(man["split"])
    assert rep["per_split"]["test_iid"]["coverage"] == 1.0                    # c-z is not tiled: not counted
    assert rep["restricted_events_not_tiled"] == ["c-z"] and rep["n_tiles_discard"] == 2
    assert rep["moved_from_ood_test_to_official"] == 2
    assert rep["per_split"]["train"]["per_event"]["a-x"] == {"listed": 2, "present": 2}


def test_low_coverage_and_missing_column_raise() -> None:
    man = _manifest([("a-x_1", "a-x", "train"), ("b-y_1", "b-y", "train"), ("a-x_3", "a-x", "val_iid")])  # b-y_2 missing
    with pytest.raises(DataIntegrityError):
        official_manifest(man, LISTS_SMALL, min_coverage=0.9)
    _, rep = official_manifest(man, LISTS_SMALL, min_coverage=0.0)
    assert rep["per_split"]["test_iid"]["coverage"] == 0.0
    with pytest.raises(DataIntegrityError):
        official_manifest(man.drop(columns="event"), LISTS_SMALL)


def test_cli_writes_manifest_and_coverage(tmp_path: Path) -> None:
    lists = load_official_lists(LISTS)
    raws = [(r, r.rsplit("_", 1)[0], "train") for ids in lists.values() for r in ids if r.startswith(("bata-", "noto-"))]
    _manifest(raws).to_parquet(tmp_path / "manifest_tiles.parquet", index=False)
    out = tmp_path / "official"
    assert main(["--manifest", str(tmp_path / "manifest_tiles.parquet"), "--out", str(out)]) == 0
    df = pd.read_parquet(out / "manifest_tiles_official.parquet")
    cov = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    assert set(df["split"]) == {"train", "val_iid", "test_iid"} and "split_dmgcd" in df.columns
    assert all(v["coverage"] == 1.0 for v in cov["per_split"].values())
    assert len(cov["restricted_events_not_tiled"]) == 12
