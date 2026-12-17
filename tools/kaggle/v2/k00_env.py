"""K00 — Environment & Access Validation (Kaggle CPU session, internet on, NO accelerator).

Checks: no GPU attached; Python / torch / torchvision / timm / rasterio / tifffile versions; the dmgcd code imports
and its fast CPU tests pass (models, data preparation, fold freeze); free disk in /kaggle/working and RAM; read access
to the pinned BRIGHT revision on Hugging Face (file list and archive sizes, no download), to the timm ResNet-34 weights
repository and to the torchvision Swin-T weights URL (HEAD only); state of the fold pre-registration (informative:
K02 needs it APPROVED); no credential files in the code input.

Output: /kaggle/working/k00/{stage_report.json, stage_log.txt, env.json}. Exit 0 PASS, 10 FAIL, 20 BLOCKED.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_lib import Stage, main_wrapper  # noqa: E402

HF_REPO, HF_REV = "Kullervo/BRIGHT", "46f202d9520cb0844a6ca4679d016d0d27a6d58c"
SWIN_URL = "https://download.pytorch.org/models/swin_t-704ceda3.pth"
TIMM_REPO = "timm/resnet34.a1_in1k"
MIN_WORKING_FREE_GB = 16.0
MIN_RAM_GB = 12.0


def body(st: Stage) -> dict[str, Any]:
    import psutil
    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        st.block(f"K00 is a CPU stage but {torch.cuda.device_count()} GPU(s) are attached: set Accelerator None")
    st.check("no_accelerator", True, "torch.cuda.device_count() == 0")
    env: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                           "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    for mod in ("torchvision", "timm", "tifffile", "rasterio", "huggingface_hub", "numpy", "scipy", "yaml"):
        try:
            env[mod] = getattr(__import__(mod), "__version__", "present")
        except ImportError as exc:
            env[mod] = None
            st.check(f"import:{mod}", False, str(exc))
    st.check("python_ge_3_10", sys.version_info >= (3, 10), env["python"])
    import timm

    st.check("timm_ge_1_0", int(timm.__version__.split(".")[0]) >= 1, timm.__version__)
    w = shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").is_dir() else st.out)
    env["working_free_gb"] = round(w.free / 1e9, 2)
    env["tmp_free_gb"] = round(shutil.disk_usage("/tmp").free / 1e9, 2)
    st.check("working_free_disk", w.free / 1e9 >= MIN_WORKING_FREE_GB, {"free_gb": env["working_free_gb"], "min_gb": MIN_WORKING_FREE_GB})
    st.check("ram", env["ram_gb"] >= MIN_RAM_GB, {"ram_gb": env["ram_gb"], "min_gb": MIN_RAM_GB})

    def hf() -> None:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(HF_REPO, revision=HF_REV, files_metadata=True)
        files = {s.rfilename: s.size for s in info.siblings}
        env["hf_bright"] = {"sha": info.sha, "files": files}
        need = {"pre-event.zip", "post-event.zip", "target.zip"}
        st.check("hf_bright_revision_readable", info.sha == HF_REV and need <= set(files),
                 {"sha": info.sha, "archives": {k: files.get(k) for k in sorted(need)}})
        mi = HfApi().model_info(TIMM_REPO, files_metadata=True)
        env["timm_weights"] = {"sha": mi.sha, "files": {s.rfilename: s.size for s in mi.siblings}}
        st.check("hf_timm_resnet34_readable", any(s.rfilename.endswith(".safetensors") for s in mi.siblings), {"sha": mi.sha})

    st.guard("hf_access", hf)

    def swin() -> None:
        import requests

        r = requests.head(SWIN_URL, allow_redirects=True, timeout=30)
        st.check("torchvision_swin_weights_reachable", r.status_code == 200,
                 {"status": r.status_code, "bytes": r.headers.get("Content-Length")})

    st.guard("swin_access", swin)
    creds = [str(p.relative_to(st.repo)) for p in st.repo.rglob("*") if p.name in ("kaggle.json", "access_token", ".env", "access_token_cache.json")]
    st.check("no_credential_files_in_code", not creds, creds or "none")
    prereg = json.loads((st.repo / "configs" / "v2" / "fold_assignment_prereg.json").read_text(encoding="utf-8"))
    env["fold_prereg_status"] = prereg.get("status")
    st.check("fold_prereg_approved (needed by K02)", prereg.get("status") == "APPROVED", prereg.get("status"), required=False)
    st.run("cpu_tests", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not slow and not network",
                         "tests/test_models_v2.py", "tests/test_prepare_bright_v2.py", "tests/test_freeze_folds_v2.py"],
           timeout_s=1500, env={"OMP_NUM_THREADS": "2"})
    (st.out / "env.json").write_text(json.dumps(env, indent=1, default=str), encoding="utf-8")
    st.facts["env"] = {k: v for k, v in env.items() if k not in ("hf_bright", "timm_weights")}
    return {"hf_bright_archive_bytes": {k: v for k, v in env.get("hf_bright", {}).get("files", {}).items() if k.endswith(".zip")}}


if __name__ == "__main__":
    raise SystemExit(main_wrapper("K00", body))
