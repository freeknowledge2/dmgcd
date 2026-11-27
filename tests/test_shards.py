"""ShardWriter / ShardReader: round trip, rotation, resume numbering, multi-process reads, corruption."""

from __future__ import annotations

import multiprocessing
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dmgcd.data.shards import ShardReader, ShardWriter
from dmgcd.errors import DataIntegrityError


def _payloads(n: int, size: int = 1000, seed: int = 0) -> dict[str, bytes]:
    rng = np.random.default_rng(seed)
    return {f"m/{i:03d}.bin": rng.integers(0, 256, size, dtype=np.uint8).tobytes() for i in range(n)}


def test_roundtrip_byte_identical(tmp_path: Path) -> None:
    data = _payloads(10)
    with ShardWriter(tmp_path / "train", "tiles", 10**9) as w:
        recs = [w.add(k, v) for k, v in data.items()]
    assert all(r[0] == "train/tiles_0000.zip" for r in recs)
    assert (tmp_path / "train" / "tiles_0000.zip").is_file()
    assert not list((tmp_path / "train").glob("*.tmp"))
    with zipfile.ZipFile(tmp_path / "train" / "tiles_0000.zip") as zf:
        assert all(zi.compress_type == zipfile.ZIP_STORED for zi in zf.infolist())
    reader = ShardReader(tmp_path)
    for sid, member, size in recs:
        assert reader.read(sid, member) == data[member]
        assert size == len(data[member])
    reader.close_all()


def test_rotation_and_batches_stay_together(tmp_path: Path) -> None:
    data = _payloads(9, size=1000)
    closed: list[str] = []
    w = ShardWriter(tmp_path / "val_iid", "tiles", 2500, on_close=lambda sid, recs: closed.append(sid))
    items = list(data.items())
    batches = [items[i : i + 3] for i in range(0, 9, 3)]
    recs = [w.add_many(b) for b in batches]
    w.close()
    for batch_recs in recs:
        assert len({r[0] for r in batch_recs}) == 1  # a batch never spans shards
    shards = sorted({r[0] for br in recs for r in br})
    assert shards == ["val_iid/tiles_0000.zip", "val_iid/tiles_0001.zip", "val_iid/tiles_0002.zip"]
    assert closed == shards
    assert len(w.closed_records) == 9


def test_numbering_continues_and_stale_tmp_removed(tmp_path: Path) -> None:
    d = tmp_path / "train"
    with ShardWriter(d, "tiles", 10**9) as w:
        w.add("a", b"1")
    (d / "tiles_0001.zip.tmp").write_bytes(b"partial")
    w2 = ShardWriter(d, "tiles", 10**9)
    removed = w2.remove_stale_tmp()
    assert [p.name for p in removed] == ["tiles_0001.zip.tmp"]
    rec = w2.add("b", b"2")
    w2.close()
    assert rec[0] == "train/tiles_0001.zip"


def test_abort_deletes_open_shard(tmp_path: Path) -> None:
    d = tmp_path / "train"
    with pytest.raises(RuntimeError):
        with ShardWriter(d, "tiles", 10**9) as w:
            w.add("a", b"1")
            raise RuntimeError("boom")
    assert not list(d.iterdir())


def test_duplicate_member_rejected(tmp_path: Path) -> None:
    w = ShardWriter(tmp_path / "t", "tiles", 10**9)
    w.add("x", b"1")
    with pytest.raises(ValueError, match="duplicate"):
        w.add("x", b"2")
    w.abort()


def _read_in_child(args: tuple[str, str, str]) -> bytes:
    root, shard, member = args
    reader = ShardReader(Path(root))
    try:
        return reader.read(shard, member)
    finally:
        reader.close_all()


def test_reads_from_two_spawned_processes(tmp_path: Path) -> None:
    data = _payloads(6)
    with ShardWriter(tmp_path / "train", "tiles", 10**9) as w:
        recs = [w.add(k, v) for k, v in data.items()]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        got = pool.map(_read_in_child, [(str(tmp_path), s, m) for s, m, _ in recs])
    assert got == [data[m] for _, m, _ in recs]


def test_reader_is_picklable_without_handles(tmp_path: Path) -> None:
    with ShardWriter(tmp_path / "train", "tiles", 10**9) as w:
        sid, member, _ = w.add("a", b"abc")
    r = ShardReader(tmp_path)
    assert r.read(sid, member) == b"abc"
    r2 = pickle.loads(pickle.dumps(r))
    assert r2._handles == {} and r2.read(sid, member) == b"abc"
    r.close_all()
    r2.close_all()


def test_time_based_rotation(tmp_path: Path) -> None:
    w = ShardWriter(tmp_path / "train", "tiles", 10**9, max_open_seconds=0.0)
    recs = [w.add(f"m{i}", b"x") for i in range(3)]
    w.close()
    assert [r[0] for r in recs] == ["train/tiles_0000.zip", "train/tiles_0001.zip", "train/tiles_0002.zip"]
    with pytest.raises(ValueError):
        ShardWriter(tmp_path / "t2", "tiles", 10, max_open_seconds=-1.0)


def test_reads_kaggle_extracted_layout(tmp_path: Path) -> None:
    """Kaggle unpacks train/tiles_0000.zip into train/tiles_0000/ when a dataset is created."""
    data = {"pre/a.png": b"AAA", "post/a.png": b"BB", "mask/a.png": b"C"}
    with ShardWriter(tmp_path / "train", "tiles", 10**9) as w:
        recs = [w.add(k, v) for k, v in data.items()]
    sid = recs[0][0]
    zpath = tmp_path / sid
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(zpath.with_suffix(""))
    zip_reader = ShardReader(tmp_path)
    assert zip_reader.layout(sid) == "zip"  # the archive wins while it exists
    zip_reader.close_all()
    zpath.unlink()
    reader = ShardReader(tmp_path)
    assert reader.layout(sid) == "dir"
    for member, payload in data.items():
        assert reader.read(sid, member) == payload
    assert reader.members(sid) == sorted(data)
    assert reader.verify([sid]) == []
    with pytest.raises(DataIntegrityError, match="not found in extracted shard"):
        reader.read(sid, "pre/missing.png")
    with pytest.raises(DataIntegrityError, match="escapes"):
        reader.read(sid, "../outside.png")
    with pytest.raises(DataIntegrityError, match="neither the archive"):
        reader.read("train/tiles_0042.zip", "pre/a.png")
    r2 = pickle.loads(pickle.dumps(reader))
    assert r2.read(sid, "post/a.png") == b"BB"


def test_corrupt_shard_raises_data_integrity(tmp_path: Path) -> None:
    payload = b"A" * 5000
    with ShardWriter(tmp_path / "train", "tiles", 10**9) as w:
        sid, member, _ = w.add("m.bin", payload)
    path = tmp_path / sid
    raw = bytearray(path.read_bytes())
    pos = raw.find(payload)
    raw[pos + 100] ^= 0xFF
    path.write_bytes(bytes(raw))
    reader = ShardReader(tmp_path)
    with pytest.raises(DataIntegrityError, match="corrupt"):
        reader.read(sid, member)
    assert reader.verify([sid]) == [f"{sid}: m.bin"]
    with pytest.raises(DataIntegrityError, match="not found"):
        reader.read(sid, "missing.bin")
    reader.close_all()
    (tmp_path / "train" / "garbage.zip").write_bytes(b"not a zip")
    with pytest.raises(DataIntegrityError, match="cannot open shard"):
        ShardReader(tmp_path).read("train/garbage.zip", "x")
