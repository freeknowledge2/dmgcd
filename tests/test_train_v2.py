"""CPU tests of the B-REDUCED trainer: resume after a real signal equals an uninterrupted run, budget log, guards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from bright_raw_synth import lock_dataset, make_bright_raw
from dmgcd.v2.budget import summarise_budget_log
from dmgcd.v2.train import load_config, loss_fn

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _drop_checkpoints(tmp_path: Path):  # noqa: ANN202 - pytest fixture
    """Delete checkpoints after each test: UNet checkpoints with optimizer state are ~0.4 GB each and would otherwise
    accumulate in pytest's retained tmp directories and starve later disk-budget tests of the suite."""
    yield
    for p in tmp_path.rglob("*.pt"):
        p.unlink(missing_ok=True)
EVENTS = {"turkey-earthquake": 3, "haiti-earthquake": 3, "beirut-explosion": 2}


def _setup(tmp: Path, events: dict[str, int] | None = None, **cfg_over: object) -> Path:
    data = tmp / "bright"
    ids = make_bright_raw(data, events or EVENTS, size=96)
    val = [i for i in ids if i.endswith("_00000000")]
    train = [i for i in ids if i not in val]
    (tmp / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (tmp / "val.txt").write_text("\n".join(val), encoding="utf-8")
    lock = lock_dataset(data, {"fold_T": (tmp / "train.txt", "train"), "fold_A": (tmp / "val.txt", "selection")}, tmp / "lock.json")
    cfg = {"dataset_lock": str(lock), "data_root": str(data), "train_list": str(tmp / "train.txt"), "val_list": str(tmp / "val.txt"), "crop": 64,
           "global_batch": 2, "max_steps": 6, "eval_every_steps": 3, "seed": 7, "min_components": 1, "keep_best_val": False}
    pol = json.loads((ROOT / "configs" / "v2" / "access_policy.json").read_text(encoding="utf-8"))
    pol["protected_events"]["fold_B"] = ["noto-earthquake"]  # frozen test composition
    (tmp / "policy.json").write_text(json.dumps(pol), encoding="utf-8")
    cfg["access_policy"] = str(tmp / "policy.json")
    cfg.update(cfg_over)
    path = tmp / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _run(cfg: Path, run_dir: Path, *extra: str, nproc: int = 1) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    base = ["-m", "dmgcd.v2.train", "--config", str(cfg), "--run-dir", str(run_dir), "--device", "cpu",
            "--num-workers", "0", "--access-log", str(run_dir.parent / "access.jsonl"), *extra]
    cmd = [sys.executable, *base] if nproc == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                      "--nproc_per_node", str(nproc), *base]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900, cwd=ROOT)


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def _assert_equal_ckpt(a: Path, b: Path) -> None:
    wa, wb = _weights(a), _weights(b)
    assert wa.keys() == wb.keys()
    diff = [k for k in wa if not torch.equal(wa[k], wb[k])]
    assert not diff, f"{len(diff)} tensors differ, e.g. {diff[:3]}"
    ca, cb = (torch.load(p, map_location="cpu", weights_only=False) for p in (a, b))
    assert ca["step"] == cb["step"] and ca["sampler"] == cb["sampler"]
    assert [h["eF1_DD"] for h in ca["history"]] == [h["eF1_DD"] for h in cb["history"]]


def test_loss_is_fp32_and_ignores_255() -> None:
    logits = torch.randn(2, 4, 8, 8).half()
    t = torch.randint(0, 4, (2, 8, 8))
    t[0, :4] = 255
    loss = loss_fn(logits, t, 0.75)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_config_guards(tmp_path: Path) -> None:
    from dmgcd.errors import ConfigMismatchError

    p = tmp_path / "c.yaml"
    p.write_text("ckpt_every_min: 20\n", encoding="utf-8")
    with pytest.raises(ConfigMismatchError):
        load_config(p)
    p.write_text("no_such_key: 1\n", encoding="utf-8")
    with pytest.raises(ConfigMismatchError):
        load_config(p)


def test_signal_resume_equals_uninterrupted(tmp_path: Path) -> None:
    cfg = _setup(tmp_path)
    full = _run(cfg, tmp_path / "full")
    assert full.returncode == 0, full.stderr[-3000:]
    part = _run(cfg, tmp_path / "part", "--debug-signal-at-step", "2")
    assert part.returncode == 0, part.stderr[-3000:]
    rep = json.loads((tmp_path / "part" / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "interrupted_checkpointed"
    assert torch.load(tmp_path / "part" / "last.pt", map_location="cpu", weights_only=False)["step"] == 2
    res = _run(cfg, tmp_path / "part", "--resume", "auto")
    assert res.returncode == 0, res.stderr[-3000:]
    _assert_equal_ckpt(tmp_path / "full" / "last.pt", tmp_path / "part" / "last.pt")
    b = summarise_budget_log(tmp_path / "part" / "budget_log.jsonl")
    assert b["n_sessions"] == 2 and b["last_step"] == 6 and b["quota_h_if_1x"] == 0.0  # CPU: no GPU quota
    prov = json.loads((tmp_path / "part" / "provenance.json").read_text(encoding="utf-8"))
    assert prov  # licence provenance written
    assert (tmp_path / "part" / "eval" / "val_step0000003.json").is_file()


def test_time_budget_status_and_config_mismatch(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, max_steps=50, eval_every_steps=0)
    r = _run(cfg, tmp_path / "run", "--time-budget-h", "0")
    assert r.returncode == 0, r.stderr[-3000:]
    rep = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "time_budget_reached"
    r2 = _run(cfg, tmp_path / "run", "--set", "lr=0.001")
    assert r2.returncode == 6, r2.stderr[-2000:]


def test_restricted_events_need_flag(tmp_path: Path) -> None:
    events = {**EVENTS, "ukraine-conflict": 2}
    cfg = _setup(tmp_path, events, sources=["bright:@rcore", "bright:@rext", "bright_benchmark_code"])
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 4, r.stderr[-2000:]  # R-ext is research_ok: restricted -> needs allow_restricted_training
    cfg2 = _setup(tmp_path / "b", events, sources=["bright", "bright_benchmark_code"])
    r2 = _run(cfg2, tmp_path / "run2")
    assert r2.returncode == 3, r2.stderr[-2000:]  # umbrella id does not declare the events


@pytest.mark.slow
def test_ddp_gloo_resume_equals_uninterrupted(tmp_path: Path) -> None:
    cfg = _setup(tmp_path)
    full = _run(cfg, tmp_path / "full", nproc=2)
    assert full.returncode == 0, full.stderr[-3000:]
    part = _run(cfg, tmp_path / "part", "--debug-signal-at-step", "2", nproc=2)
    assert part.returncode == 0, part.stderr[-3000:]
    res = _run(cfg, tmp_path / "part", nproc=2)
    assert res.returncode == 0, res.stderr[-3000:]
    _assert_equal_ckpt(tmp_path / "full" / "last.pt", tmp_path / "part" / "last.pt")


def test_pending_fold_composition_blocks_training(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, access_policy=str(ROOT / "configs" / "v2" / "access_policy.json"))
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 3, r.stderr[-2000:]  # fold_B events null in the real policy -> fail closed


def test_training_on_fold_b_event_refused(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, {**EVENTS, "noto-earthquake": 2})
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 3, r.stderr[-2000:]


@pytest.mark.slow
def test_ddp_frequent_periodic_checkpoints_do_not_deadlock(tmp_path: Path) -> None:
    """ckpt_every_min ~ 0: per-rank clocks would disagree almost every step without the agreed flags."""
    cfg = _setup(tmp_path, eval_every_steps=0, ckpt_every_min=0.0001)
    env_timeout = _run(cfg, tmp_path / "run", nproc=2)
    assert env_timeout.returncode == 0, env_timeout.stderr[-3000:]
    log = [json.loads(x) for x in (tmp_path / "run" / "budget_log.jsonl").read_text().splitlines()]
    assert sum(r["event"] == "checkpoint" and r.get("reason") == "periodic" for r in log) >= 3


def test_m1_micro_batches_extension_and_manifest(tmp_path: Path) -> None:
    """M1 trains through the shared loop with gradient accumulation; max_steps may grow on resume (recorded), not shrink."""
    cfg = _setup(tmp_path, model="dual_r34_unet", micro_batch=1, max_steps=3, eval_every_steps=3)
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 0, r.stderr[-3000:]
    man = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["model"] == "dual_r34_unet" and man["micro_batch"] == 1 and man["accum_steps"] == 2
    assert man["parameters"]["total"] == man["parameters"]["trainable"] > 40_000_000
    assert man["dataset_lock"]["train_list"]["name"] == "fold_T" and man["dataset_lock"]["files_verified"] > 0
    ext = _run(cfg, tmp_path / "run", "--set", "max_steps=5")
    assert ext.returncode == 0, ext.stderr[-3000:]
    ck = torch.load(tmp_path / "run" / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 5 and ck["extensions"] == [{"at_step": 3, "max_steps_from": 3, "max_steps_to": 5}]
    shrink = _run(cfg, tmp_path / "run", "--set", "max_steps=4")
    assert shrink.returncode == 6, shrink.stderr[-2000:]


def test_dataset_lock_refusals(tmp_path: Path) -> None:
    cfg_path = _setup(tmp_path, max_steps=1, eval_every_steps=0)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    def run_with(name: str, **over: object) -> int:
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump({**cfg, **over}), encoding="utf-8")
        return _run(p, tmp_path / name).returncode

    assert run_with("nolock", dataset_lock=None) == 3
    lock = json.loads(Path(cfg["dataset_lock"]).read_text(encoding="utf-8"))
    for entry in lock["lists"].values():
        if entry["name"] == "fold_A":
            entry["role"] = "decision"  # the validation list declared as the locked decision fold
    (tmp_path / "lock_dec.json").write_text(json.dumps(lock), encoding="utf-8")
    assert run_with("decision", dataset_lock=str(tmp_path / "lock_dec.json")) == 3
    assert run_with("swapped", train_list=cfg["val_list"], val_list=cfg["train_list"]) == 3  # roles do not match
    (tmp_path / "other.txt").write_text("turkey-earthquake_00000001\n", encoding="utf-8")
    assert run_with("unlisted", train_list=str(tmp_path / "other.txt")) == 3
    lock["status"] = "DRAFT"
    (tmp_path / "lock_draft.json").write_text(json.dumps(lock), encoding="utf-8")
    assert run_with("draft", dataset_lock=str(tmp_path / "lock_draft.json")) == 3
    tif = next((Path(cfg["data_root"]) / "target").glob("*.tif"))
    man = Path(cfg["data_root"]) / "DATASET_MANIFEST.json"
    man.write_text(man.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert run_with("manifest") == 3
    assert tif.is_file()


def test_tampered_file_detected(tmp_path: Path) -> None:
    cfg_path = _setup(tmp_path, max_steps=1, eval_every_steps=0, verify_files=1000)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tif = sorted((Path(cfg["data_root"]) / "post-event").glob("*.tif"))[0]
    tif.write_bytes(tif.read_bytes()[:-1] + b"\x00")
    r = _run(cfg_path, tmp_path / "run")
    assert r.returncode == 3, r.stderr[-2000:]


def test_pretrained_weights_need_registry_and_sha(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, model="dual_r34_unet", encoder_weights=str(tmp_path / "w.pth"), max_steps=1)
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 6, r.stderr[-2000:]  # encoder_weights without encoder_weights_sha256
    cfg2 = _setup(tmp_path / "b", model="damageformer", encoder_weights=str(tmp_path / "w.pth"),
                  encoder_weights_sha256="ab" * 32, max_steps=1)
    r2 = _run(cfg2, tmp_path / "run2")
    assert r2.returncode == 6, r2.stderr[-2000:]  # sha256 does not start with the registered 704ceda3 prefix


def test_pinned_weights_without_path_refused(tmp_path: Path) -> None:
    """M1/M2 with a pinned encoder sha but no file path would silently train from random weights: refused (code 6)."""
    cfg = _setup(tmp_path, model="dual_r34_unet", encoder_weights_sha256="ab" * 32, max_steps=1, eval_every_steps=0)
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 6, r.stderr[-2000:]
    assert "random weights" in json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))["message"]


def test_pinned_lock_and_policy_sha(tmp_path: Path) -> None:
    """Frozen configs pin the sha256 of the dataset lock and the access policy: a stale or edited file is refused (3),
    the right files are accepted and recorded in the run manifest; --allow-config-change is recorded too."""
    from dmgcd.io_utils import sha256_file

    cfg_path = _setup(tmp_path, max_steps=2, eval_every_steps=0)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    good = {"dataset_lock_sha256": sha256_file(Path(cfg["dataset_lock"])), "access_policy_sha256": sha256_file(Path(cfg["access_policy"]))}

    def write(name: str, **over: object) -> Path:
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump({**cfg, **good, **over}), encoding="utf-8")
        return p

    assert _run(write("badlock", dataset_lock_sha256="0" * 64), tmp_path / "badlock").returncode == 3
    assert _run(write("badpol", access_policy_sha256="0" * 64), tmp_path / "badpol").returncode == 3
    r = _run(write("ok"), tmp_path / "ok", "--debug-signal-at-step", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    man = json.loads((tmp_path / "ok" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["pinned_inputs_verified"] == good and man["allow_config_change_flag"] is False
    r2 = _run(write("ok", weight_decay=0.01), tmp_path / "ok", "--allow-config-change")
    assert r2.returncode == 0, r2.stderr[-3000:]
    man2 = json.loads((tmp_path / "ok" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man2["allow_config_change_flag"] is True and man2["config_change_allowed_keys"] == ["weight_decay"]
    assert any(e.get("allow_config_change") for e in man2["extensions"])


def test_val_max_tiles_subset(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, max_steps=1, eval_every_steps=1, val_max_tiles=2)
    r = _run(cfg, tmp_path / "run")
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))["n_val_tiles"] == 2


@pytest.mark.slow
def test_m1_ddp_gloo_resume_equals_uninterrupted(tmp_path: Path) -> None:
    cfg = _setup(tmp_path, model="dual_r34_unet", micro_batch=1, eval_every_steps=0, max_steps=4, sync_bn=False)
    full = _run(cfg, tmp_path / "full", nproc=2)
    assert full.returncode == 0, full.stderr[-3000:]
    part = _run(cfg, tmp_path / "part", "--debug-signal-at-step", "2", nproc=2)
    assert part.returncode == 0, part.stderr[-3000:]
    res = _run(cfg, tmp_path / "part", nproc=2)
    assert res.returncode == 0, res.stderr[-3000:]
    _assert_equal_ckpt(tmp_path / "full" / "last.pt", tmp_path / "part" / "last.pt")
    ck = torch.load(tmp_path / "part" / "last.pt", map_location="cpu", weights_only=False)
    assert len(ck["rng_per_rank"]) == 2  # every rank's RNG state is saved and restored on its own rank


@pytest.mark.slow
def test_m2_ddp_gloo_smoke(tmp_path: Path) -> None:
    """DamageFormer under DDP: frozen unused Swin parameters must not stall gradient reduction."""
    cfg = _setup(tmp_path, model="damageformer", eval_every_steps=2, max_steps=2)
    r = _run(cfg, tmp_path / "run", nproc=2)
    assert r.returncode == 0, r.stderr[-3000:]
