"""Run manifests: every result file records exactly how it was produced.

write_result() is the ONLY way metrics should reach disk. RESULTS.md and the
resume numbers are generated from these JSON files, never typed by hand.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("results")
TRACKED_PACKAGES = [
    "numpy", "torch", "transformers", "vllm", "trl", "peft", "diffusers",
    "accelerate", "sqlglot", "obp", "pyspark", "lightgbm", "scikit-learn",
    "c2pa-python", "faiss-cpu", "faiss-gpu",
]


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _gpu_name() -> str | None:
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def config_hash(config: dict) -> str:
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def run_manifest(config: dict) -> dict:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": _gpu_name(),
        "packages": versions,
        "config_hash": config_hash(config),
        "config": config,
    }


def _json_safe(value: Any) -> Any:
    """Replace NaN/Infinity with null, recursively.

    json.dumps emits bare NaN and Infinity tokens, which no strict JSON parser
    accepts. results/*.json is the only sanctioned route for a metric to reach
    disk (hard rule 1), so these files have to be readable by anything, not just
    by Python. A metric that is genuinely undefined -- style_other on a
    single-brand set, say -- is null, which is what it means.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_result(name: str, metrics: dict[str, Any], config: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Write results/<name>.json with metrics + manifest. Overwrites same name."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    payload = {"name": name, "metrics": _json_safe(metrics), "manifest": run_manifest(config)}
    # default=str, matching config_hash(): a Path or similar in the config must not
    # raise here, after the GPU work that produced these metrics is already done.
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path
