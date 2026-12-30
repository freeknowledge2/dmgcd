"""ZIP-packed data root (K01 on Kaggle, 2026-12-30): identical bytes, manifest, tensors and checks as loose files.

What is tested: ``dmgcd.v2.packed`` read/sha/list/exists; ``prepare_bright_v2.py --extract --pack zip`` against the
loose extraction (byte-identical DATASET_MANIFEST.json and composition.csv); ``BrightRawDataset`` arrays from both
layouts (also after pickling, as in DataLoader workers); ``dataset_lock.verify_run_inputs``-style re-hashing; the
loader benchmark's tile filter; and that the packed root is smaller than the unpacked one.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_prepare_bright_v2 import _events, _run  # noqa: E402
from bright_synth import make_synth_bright  # noqa: E402

from dmgcd.errors import DataIntegrityError  # noqa: E402
from dmgcd.v2 import packed  # noqa: E402
from dmgcd.v2.data import BrightRawDataset  # noqa: E402
from dmgcd.v2.manifest import file_entries  # noqa: E402


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("packed")
    sb = make_synth_bright(tmp / "src", _events(), seed=1)
    loose, zipped = tmp / "loose", tmp / "zipped"
    for out, extra in ((loose, ()), (zipped, ("--pack", "zip"))):
        r = _run(sb.config_path, out, "--extract", *extra, zip_dir=sb.zip_dir)
        assert r.returncode == 0, r.stderr[-3000:]
    return loose, zipped


def test_extraction_layouts_and_identical_manifest(roots: tuple[Path, Path]) -> None:
    loose, zipped = roots
    assert not any((zipped / d).exists() for d in packed.LAYOUT_DIRS) and all(packed.pack_path(zipped, d).is_file() for d in packed.LAYOUT_DIRS)
    assert not packed.is_packed(loose) and packed.is_packed(zipped)
    assert (zipped / "DATASET_MANIFEST.json").read_bytes() == (loose / "DATASET_MANIFEST.json").read_bytes()
    assert (zipped / "composition.csv").read_bytes() == (loose / "composition.csv").read_bytes()
    assert file_entries(zipped) == file_entries(loose)
    stored = sum(packed.pack_path(zipped, d).stat().st_size for d in packed.LAYOUT_DIRS)
    assert stored < sum(f.stat().st_size for f in loose.rglob("*.tif"))


def test_bytes_sha_exists_and_missing(roots: tuple[Path, Path]) -> None:
    loose, zipped = roots
    rels = [e["path"] for e in file_entries(loose)]
    for rel in rels:
        assert packed.read_bytes(zipped, rel) == (loose / rel).read_bytes()
        assert packed.sha256(zipped, rel) == packed.sha256(loose, rel) and packed.exists(zipped, rel)
    assert not packed.exists(zipped, "target/nope_building_damage.tif")
    with pytest.raises(DataIntegrityError):
        packed.read_bytes(zipped, "target/nope_building_damage.tif")
    with pytest.raises(DataIntegrityError):
        packed.read_bytes(zipped, "elsewhere/x.tif")


def test_dataset_tensors_identical_and_picklable(roots: tuple[Path, Path]) -> None:
    loose, zipped = roots
    ids = sorted({e["tile_id"] for e in file_entries(loose)})
    a = BrightRawDataset(loose, ids, train=False)
    b = pickle.loads(pickle.dumps(BrightRawDataset(zipped, ids, train=False)))
    for tid in ids:
        for x, y in zip(a.load(tid), b.load(tid)):
            assert x.dtype == y.dtype and np.array_equal(x, y)
    ta = BrightRawDataset(loose, ids, train=True, crop=32, seed=3)
    tb = BrightRawDataset(zipped, ids, train=True, crop=32, seed=3)
    for i in range(len(ids)):
        ia, ib = ta[i], tb[i]
        for k in ("pre", "post", "mask"):
            assert ia[k].dtype == ib[k].dtype and bool((ia[k] == ib[k]).all())


def test_lock_style_rehash_and_loader_filter(roots: tuple[Path, Path]) -> None:
    import json

    loose, zipped = roots
    man = json.loads((zipped / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    assert all(packed.sha256(zipped, f["path"]) == f["sha256"] for f in man["files"])
    ids = sorted({f["tile_id"] for f in man["files"]})
    assert [i for i in ids if packed.exists(zipped, f"target/{i}_building_damage.tif")] == ids
