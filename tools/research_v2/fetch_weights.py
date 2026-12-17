"""Fetch the approved ImageNet encoder weights for M1 and M2 into local, sha256-pinned files (CPU, internet on).

* M1 ``dual_r34_unet``: timm ``resnet34.a1_in1k`` (``timm.create_model(..., pretrained=True)``; Hugging Face Hub
  ``timm/resnet34.a1_in1k``), saved as a plain state_dict ``resnet34_a1_in1k.pth`` (the classifier ``fc`` is kept in
  the file and dropped when loading the encoders).
* M2 ``damageformer``: torchvision ``Swin_T_Weights.IMAGENET1K_V1`` downloaded with ``check_hash=True`` (torch hub
  verifies that the file's sha256 starts with the 8 hex digits in its name, ``704ceda3``) and copied byte for byte as
  ``swin_t-704ceda3.pth``.

Entries must exist in ``configs/v2/weights_registry_v2.yaml`` (registry prefix checked). Writes
``weights_fetch.json`` with path, bytes, sha256, source and versions for each file; campaign runs pass the sha256 as
``encoder_weights_sha256``. The weights stay in the private notebook output (never in the repository).

``python tools/research_v2/fetch_weights.py --out /kaggle/working/k03/weights``
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_torch_save, atomic_write_json, sha256_file
from dmgcd.platform_utils import project_root


def _registry() -> dict[str, Any]:
    return yaml.safe_load((project_root() / "configs" / "v2" / "weights_registry_v2.yaml").read_text(encoding="utf-8"))["weights"]


def fetch_resnet34(out: Path) -> dict[str, Any]:
    """timm resnet34.a1_in1k -> state_dict file."""
    import timm

    m = timm.create_model("resnet34.a1_in1k", pretrained=True)
    path = out / "resnet34_a1_in1k.pth"
    atomic_torch_save({k: v.detach().cpu() for k, v in m.state_dict().items()}, path)
    return {"entry": "timm_resnet34_a1_in1k", "model": "dual_r34_unet", "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "source": "timm.create_model('resnet34.a1_in1k', pretrained=True)",
            "pretrained_cfg": {k: str(v) for k, v in getattr(m, "pretrained_cfg", {}).items() if k in ("hf_hub_id", "tag", "license", "url")},
            "timm": timm.__version__}


def fetch_swin_t(out: Path) -> dict[str, Any]:
    """torchvision Swin_T_Weights.IMAGENET1K_V1 -> original file (hash-checked by torch hub)."""
    import torchvision
    from torchvision.models import Swin_T_Weights

    url = Swin_T_Weights.IMAGENET1K_V1.url
    hub_dir = out / "_hub"
    torch.hub.load_state_dict_from_url(url, model_dir=str(hub_dir), map_location="cpu", check_hash=True, progress=False)
    src = hub_dir / Path(url).name
    path = out / Path(url).name
    shutil.copyfile(src, path)
    shutil.rmtree(hub_dir, ignore_errors=True)
    return {"entry": "torchvision_swin_t_imagenet1k_v1", "model": "damageformer", "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "source": url, "torchvision": torchvision.__version__}


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=("dual_r34_unet", "damageformer"), default=None)
    return ap.parse_args(argv)


@cli_entry("out", command="fetch_weights")
def main(argv: list[str] | None = None) -> CliResult:
    """Fetch, check against the registry, write weights_fetch.json."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    a.out.mkdir(parents=True, exist_ok=True)
    reg = _registry()
    got = []
    for name, fn in (("dual_r34_unet", fetch_resnet34), ("damageformer", fetch_swin_t)):
        if a.only and a.only != name:
            continue
        rec = fn(a.out)
        entry = reg.get(rec["entry"])
        if entry is None or name not in entry["used_by"] or not entry["research_ok"]:
            raise DataIntegrityError(f"{rec['entry']} is not an approved entry for {name} in weights_registry_v2.yaml", context={})
        pre = entry.get("sha256_prefix")
        if pre and not rec["sha256"].startswith(pre):
            raise DataIntegrityError(f"{rec['path']}: sha256 {rec['sha256'][:12]}... does not start with registered {pre}", context={})
        rec["license"] = entry["license"]
        got.append(rec)
    atomic_write_json(a.out / "weights_fetch.json", {"schema": "dmgcd.weights_fetch_v2/1", "files": got, "torch": torch.__version__})
    return CliResult(status="OK", details={"files": got}, summary=[f"{r['model']}: {Path(r['path']).name} sha256 {r['sha256'][:16]}..." for r in got])


if __name__ == "__main__":
    raise SystemExit(main())
