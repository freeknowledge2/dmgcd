"""ChangeMamba (MambaBDA) behind the project's model contract — active only after a binding sm_75 gate.

The wrapper is built only when ALL of these hold (:func:`changemamba_status`):

1. ``reports/kernel_gate.json``: ``status == "PASS"``, ``binding is true``, ``platform == "kaggle"``;
2. ``third_party/ChangeMamba`` exists and its git HEAD equals ``third_party/CHANGEMAMBA_COMMIT``;
3. the license registry has the ``changemamba_code`` entry (``licenses.py`` reads
   ``third_party/ChangeMamba/LICENSE``; a missing file leaves ``license_ids = UNKNOWN`` and
   ``commercial_ok: unknown`` — allowed on the research track only).

Otherwise :class:`ModelUnavailableError` (exit 2) with the failed conditions. The BDA model class is found
by a grep-equivalent search (``class .*BDA`` / ``class .*Mamba.*Damage``) in the third-party tree and
imported from that file. SAR (1 channel) is replicated to 3 channels. The outputs are mapped onto
``{"loc", "dmg"}`` by the mandatory ``output_map`` of the config::

    output_map:
      loc: {output: "0", channels: [0, 1], reduce: diff, bias_param: "main_clf.bias"}
      dmg: {output: "1", channels: [2, 3, 4], reduce: none}

``output`` is a dict key or a tuple index (as a string), ``channels`` selects channels of that tensor,
``reduce: diff`` turns a 2-class softmax head into one logit (``x[c1] - x[c0]``, same sigmoid), ``none``
keeps the selected channels. The mapped shapes are validated on every forward. ``bias_param`` (optional)
names the localisation head bias to initialise from ``bldg_prior``; without it a WARNING is logged.
"""

from __future__ import annotations

import importlib
import json
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from dmgcd.errors import ConfigMismatchError, ModelUnavailableError
from dmgcd.licenses import load_registry
from dmgcd.models.siamese_unet import check_inputs, prior_logit
from dmgcd.platform_utils import project_root

__all__ = [
    "THIRD_PARTY_DIR",
    "COMMIT_FILE",
    "BDA_CLASS_PATTERN",
    "ChangeMambaStatus",
    "changemamba_status",
    "find_bda_class",
    "parse_output_map",
    "ChangeMambaWrapper",
]

log = logging.getLogger(__name__)

THIRD_PARTY_DIR = Path("third_party") / "ChangeMamba"
COMMIT_FILE = Path("third_party") / "CHANGEMAMBA_COMMIT"
BDA_CLASS_PATTERN = re.compile(r"^\s*class\s+(\w*BDA\w*|\w*Mamba\w*Damage\w*)\s*[\(:]", re.MULTILINE)
_REDUCE = ("none", "diff")


@dataclass
class ChangeMambaStatus:
    """Result of the availability check."""

    available: bool
    reasons: list[str] = field(default_factory=list)
    repo: Path | None = None
    commit: str | None = None
    license_ids: list[str] = field(default_factory=list)


def _git_head(repo: Path) -> str | None:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("git rev-parse in %s failed: %s", repo, exc)
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def changemamba_status(root: Path | None = None, kernel_gate: Path | None = None) -> ChangeMambaStatus:
    """Check the three activation conditions (module docstring); never raises."""
    root = Path(root) if root is not None else project_root()
    gate_path = Path(kernel_gate) if kernel_gate is not None else root / "reports" / "kernel_gate.json"
    reasons: list[str] = []
    if not gate_path.is_file():
        reasons.append(f"kernel gate report missing: {gate_path}")
    else:
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            gate = {}
            reasons.append(f"kernel gate report unreadable ({gate_path}): {exc}")
        if gate:
            if gate.get("status") != "PASS":
                reasons.append(f"kernel gate status {gate.get('status')} (reasons {gate.get('reasons')})")
            if gate.get("binding") is not True:
                reasons.append("kernel gate not binding")
            if gate.get("platform") != "kaggle":
                reasons.append(f"kernel gate platform {gate.get('platform')!r}, expected 'kaggle'")
    repo = root / THIRD_PARTY_DIR
    commit: str | None = None
    if not repo.is_dir():
        reasons.append(f"{repo} not found")
    else:
        pin_file = root / COMMIT_FILE
        if not pin_file.is_file():
            reasons.append(f"{pin_file} not found (third_party/ChangeMamba must be pinned)")
        else:
            pinned = pin_file.read_text(encoding="utf-8").strip()
            commit = _git_head(repo)
            if commit is None:
                reasons.append(f"cannot read the git HEAD of {repo}")
            elif commit != pinned:
                reasons.append(f"{repo} is at {commit}, pinned commit is {pinned}")
    license_ids: list[str] = []
    try:
        entry = load_registry().entries.get("changemamba_code")
    except Exception as exc:  # noqa: BLE001 - registry problems become an unavailability reason, logged
        log.warning("license registry could not be loaded: %s", exc)
        entry = None
        reasons.append(f"license registry unreadable: {exc}")
    if entry is None:
        reasons.append("license registry has no changemamba_code entry")
    else:
        license_ids = list(entry.license_ids)
        if license_ids == ["UNKNOWN"]:
            log.warning("changemamba_code license UNKNOWN (no LICENSE file read): commercial_ok stays unknown")
    return ChangeMambaStatus(available=not reasons, reasons=reasons, repo=repo if repo.is_dir() else None, commit=commit, license_ids=license_ids)


def find_bda_class(repo: Path) -> tuple[str, str, list[str]]:
    """Search ``repo`` like ``grep -rn "class .*BDA\\|class .*Mamba.*Damage"``.

    Returns:
        ``(module_dotted_path, class_name, grep_lines)`` of the first hit (sorted by path).

    Raises:
        ModelUnavailableError: no matching class (message carries the grep result).
    """
    repo = Path(repo)
    lines: list[str] = []
    hits: list[tuple[Path, str]] = []
    for path in sorted(repo.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            lines.append(f"{path}: unreadable ({exc})")
            continue
        for m in BDA_CLASS_PATTERN.finditer(text):
            lineno = text.count("\n", 0, m.start()) + 1
            lines.append(f"{path.relative_to(repo).as_posix()}:{lineno}:{m.group(0).strip()}")
            hits.append((path, m.group(1)))
    if not hits:
        raise ModelUnavailableError(
            f"no ChangeMamba BDA model class in {repo} (grep 'class .*BDA|class .*Mamba.*Damage': {lines or 'no matches'})",
            context={"repo": str(repo), "grep": lines},
        )
    path, cls = hits[0]
    module = ".".join(path.relative_to(repo).with_suffix("").parts)
    return module, cls, lines


def parse_output_map(output_map: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Validate ``output_map`` (module docstring).

    Raises:
        ConfigMismatchError: missing map, missing ``loc``/``dmg``, bad ``channels``/``reduce``, or a
            mapping that cannot yield 1 loc channel and 3 damage channels.
    """
    if output_map is None:
        raise ConfigMismatchError(
            "model changemamba needs output_map (mapping of the ChangeMamba outputs onto loc/dmg); see changemamba_wrapper docstring",
            context={"output_map": None},
        )
    out: dict[str, dict[str, Any]] = {}
    for key, want in (("loc", 1), ("dmg", 3)):
        spec = output_map.get(key)
        if not isinstance(spec, Mapping):
            raise ConfigMismatchError(f"output_map.{key} must be a mapping, got {spec!r}", context={"key": key})
        output = str(spec.get("output", ""))
        channels = spec.get("channels")
        reduce = str(spec.get("reduce", "none"))
        if not output:
            raise ConfigMismatchError(f"output_map.{key}.output missing", context={"key": key})
        if not isinstance(channels, list) or not channels or not all(isinstance(c, int) and c >= 0 for c in channels):
            raise ConfigMismatchError(f"output_map.{key}.channels must be a non-empty list of channel indices, got {channels!r}", context={"key": key})
        if reduce not in _REDUCE:
            raise ConfigMismatchError(f"output_map.{key}.reduce must be one of {_REDUCE}, got {reduce!r}", context={"key": key})
        n = 1 if reduce == "diff" else len(channels)
        if reduce == "diff" and len(channels) != 2:
            raise ConfigMismatchError(f"output_map.{key}: reduce diff needs exactly 2 channels, got {channels}", context={"key": key})
        if n != want:
            raise ConfigMismatchError(f"output_map.{key} yields {n} channel(s), the contract needs {want}", context={"key": key, "channels": channels})
        out[key] = {"output": output, "channels": list(channels), "reduce": reduce, "bias_param": spec.get("bias_param")}
    return out


def _select(outputs: Any, spec: Mapping[str, Any]) -> Tensor:
    key = spec["output"]
    if isinstance(outputs, Mapping):
        if key not in outputs:
            raise ConfigMismatchError(f"output_map: model outputs have no key {key!r} (keys {sorted(outputs)})", context={"key": key})
        t = outputs[key]
    elif isinstance(outputs, (tuple, list)):
        if not key.isdigit() or int(key) >= len(outputs):
            raise ConfigMismatchError(f"output_map: index {key!r} invalid for a {len(outputs)}-tuple of outputs", context={"key": key})
        t = outputs[int(key)]
    elif isinstance(outputs, Tensor) and key == "0":
        t = outputs
    else:
        raise ConfigMismatchError(f"output_map: unsupported model output type {type(outputs).__name__}", context={"type": type(outputs).__name__})
    if not isinstance(t, Tensor) or t.ndim != 4:
        raise ConfigMismatchError(f"output_map: output {key!r} is not a 4-D tensor", context={"key": key})
    ch = spec["channels"]
    if max(ch) >= t.shape[1]:
        raise ConfigMismatchError(f"output_map: channels {ch} out of range for output {key!r} with {t.shape[1]} channels", context={"key": key})
    if spec["reduce"] == "diff":
        return t[:, ch[1]: ch[1] + 1] - t[:, ch[0]: ch[0] + 1]
    return t[:, ch]


class ChangeMambaWrapper(nn.Module):
    """ChangeMamba BDA model with the project's ``forward(pre, post) -> {"loc", "dmg"}`` contract.

    Args:
        cfg: training config (``output_map``, ``model_kwargs``, optional ``in_chans_pre``/``in_chans_post``).
        bldg_prior: building share; initialises ``output_map.loc.bias_param`` when given (else WARNING
            "bldg_prior nieużyty").
        root: repository root (tests); default :func:`project_root`.

    Raises:
        ModelUnavailableError: activation conditions not met or no BDA class found (exit 2).
        ConfigMismatchError: invalid ``output_map`` (exit 6).
    """

    def __init__(self, cfg: Any, bldg_prior: float, root: Path | None = None) -> None:
        super().__init__()
        self.output_map = parse_output_map(getattr(cfg, "output_map", None))
        status = changemamba_status(root)
        if not status.available:
            raise ModelUnavailableError(
                "ChangeMamba unavailable: " + "; ".join(status.reasons) + " -> use crossattn_unet (python -m dmgcd.model_b_gate)",
                context={"reasons": status.reasons},
            )
        assert status.repo is not None
        module_name, cls_name, grep_lines = find_bda_class(status.repo)
        if str(status.repo) not in sys.path:
            sys.path.insert(0, str(status.repo))
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - any import failure of third-party code -> unavailable (logged with context)
            raise ModelUnavailableError(f"cannot import {module_name} from {status.repo}: {type(exc).__name__}: {exc}",
                                        context={"module": module_name, "grep": grep_lines}) from exc
        self.c_pre = int(getattr(cfg, "in_chans_pre", 3))
        self.c_post = int(getattr(cfg, "in_chans_post", 1))
        kwargs = dict(getattr(cfg, "model_kwargs", None) or {})
        self.net = getattr(module, cls_name)(**kwargs)
        self.source = {"module": module_name, "class": cls_name, "commit": status.commit, "license_ids": status.license_ids}
        log.info("ChangeMamba model %s.%s at commit %s", module_name, cls_name, status.commit)
        self._init_loc_bias(float(bldg_prior))

    def _init_loc_bias(self, bldg_prior: float) -> None:
        spec = self.output_map["loc"]
        name = spec.get("bias_param")
        if not name:
            log.warning("bldg_prior nieużyty: output_map.loc.bias_param not set, ChangeMamba localisation bias keeps its default init")
            return
        params = dict(self.net.named_parameters())
        if name not in params:
            raise ConfigMismatchError(f"output_map.loc.bias_param {name!r} is not a parameter of the ChangeMamba model", context={"bias_param": name})
        bias = params[name]
        logit = prior_logit(bldg_prior)
        with torch.no_grad():
            if spec["reduce"] == "diff":
                c0, c1 = spec["channels"]
                bias[c0] = 0.0
                bias[c1] = logit
            else:
                bias[spec["channels"][0]] = logit

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        """Return logits ``{"loc": (B,1,H,W), "dmg": (B,3,H,W)}`` at the input resolution."""
        check_inputs(pre, post, self.c_pre, self.c_post)
        post3 = post.expand(-1, 3, -1, -1) if post.shape[1] == 1 else post
        outputs = self.net(pre, post3)
        res = {k: _select(outputs, self.output_map[k]) for k in ("loc", "dmg")}
        b, _, h, w = pre.shape
        for k, c in (("loc", 1), ("dmg", 3)):
            if tuple(res[k].shape) != (b, c, h, w):
                raise ConfigMismatchError(f"output_map: {k} has shape {tuple(res[k].shape)}, expected {(b, c, h, w)}", context={"key": k})
        return res
