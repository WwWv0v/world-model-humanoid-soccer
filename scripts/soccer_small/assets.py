from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .common import ROOT, UPSTREAM, ARCHIVE_SHA256, SOURCE_COMMIT, sha256, write_json

PINNED_FILES = {
    "utils/runner.py": "6abda9d591ab2babe21e75e1cae2462ca077c3914851b90cac5eee83ce56cf15",
    "envs/t1.py": "09fee21401035628a432d2e1659e8202ac02a664441031b547efb91db7ef6acd",
    "logs/model.pth": "fed54f8af5976c49b39f381ff3325b621922932fa33153e594befab3c928d3db",
}


def prepare(archive=None):
    """Restore the unmodified published archive, including the actual checkpoint."""
    candidates = ([Path(archive)] if archive else []) + [
        ROOT / "third_party/soccer_paper_materials/code/code.zip",
        UPSTREAM.parent / "code.zip",
    ]
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        source = UPSTREAM.parent / "code.zip"
        source.parent.mkdir(parents=True, exist_ok=True)
        temporary = source.with_suffix(".download")
        with urllib.request.urlopen(
            "https://zenodo.org/records/21620490/files/code.zip?download=1", timeout=60
        ) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        if sha256(temporary) != ARCHIVE_SHA256:
            temporary.unlink()
            raise RuntimeError("Downloaded archive differs from the pinned publication")
        temporary.replace(source)
    if sha256(source) != ARCHIVE_SHA256:
        raise RuntimeError("Archive SHA256 mismatch; refusing a different baseline")
    if UPSTREAM.exists():
        return verify_assets()
    UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(UPSTREAM.parent)) as temporary:
        with zipfile.ZipFile(source) as archive_file:
            for item in archive_file.infolist():
                name = Path(item.filename)
                if name.is_absolute() or ".." in name.parts or (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError("Unsafe archive member")
            archive_file.extractall(temporary)
        restored = Path(temporary) / "code"
        for name, expected in PINNED_FILES.items():
            if sha256(restored / name) != expected:
                raise RuntimeError("Unexpected upstream source: " + name)
        restored.rename(UPSTREAM)
    manifest = {"archive_sha256": ARCHIVE_SHA256, "materials_commit": SOURCE_COMMIT,
                "files": {str(p.relative_to(UPSTREAM)): sha256(p)
                          for p in sorted(UPSTREAM.rglob("*")) if p.is_file()}}
    write_json(UPSTREAM.parent / "manifest.json", manifest)
    return verify_assets()


def verify_assets():
    manifest_path = UPSTREAM.parent / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Run ./soccer-small prepare first")
    manifest = json.loads(manifest_path.read_text())
    if manifest["archive_sha256"] != ARCHIVE_SHA256:
        raise RuntimeError("Asset archive identity changed")
    for name, expected in manifest["files"].items():
        path = UPSTREAM / name
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError("Upstream file changed: " + name)
    for name, expected in PINNED_FILES.items():
        if sha256(UPSTREAM / name) != expected:
            raise RuntimeError("Pinned source changed: " + name)
    if not (UPSTREAM / "logs/model.pth").is_file():
        raise RuntimeError("Published checkpoint is missing")
    return {"ready": True, "upstream": str(UPSTREAM), "archive_sha256": ARCHIVE_SHA256,
            "checkpoint_sha256": sha256(UPSTREAM / "logs/model.pth")}


def doctor(device="cuda:0"):
    problems = []
    try:
        assets = verify_assets()
    except (OSError, RuntimeError) as error:
        assets = {"ready": False}
        problems.append(str(error))
    dependencies = {}
    for name in ("isaacgym", "torch", "pinocchio", "yaml", "tensorboard", "wandb", "imageio"):
        dependencies[name] = importlib.util.find_spec(name) is not None
        if not dependencies[name]:
            problems.append("Missing dependency: " + name)
    cuda, hardware, warnings = None, None, []
    try:
        detected = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10)
        if detected.returncode == 0:
            hardware = detected.stdout.strip()
            if device.startswith("cuda") and any(float(line.rsplit(",", 1)[1]) >= 12.
                                                  for line in hardware.splitlines()):
                warnings.append("Blackwell requires a native PhysX smoke test; package import and a torch CUDA kernel do not establish compatibility")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    if dependencies["isaacgym"]:
        try:
            # Isaac Gym must be imported before torch. Finding a package is not enough.
            import isaacgym  # noqa: F401
            import torch
            cuda = {"available": torch.cuda.is_available(), "torch": torch.__version__}
            x = torch.ones(4, device="cpu")
            (x*x).sum().item()
            if device.startswith("cuda") and not cuda["available"]:
                problems.append("CUDA is not available")
            elif device.startswith("cuda"):
                x = torch.ones(4, device=device)
                (x * x).sum().item()
                cuda["gpu"] = torch.cuda.get_device_name(0)
            from isaacgym import gymapi, gymtorch  # noqa: F401
            if dependencies["pinocchio"]:
                import pinocchio
                cuda["pinocchio"] = pinocchio.__version__
        except Exception as error:
            problems.append("Isaac Gym/CUDA import or kernel failed: " + str(error))
    else:
        problems.append("Isaac Sim/Isaac Lab cannot replace Isaac Gym Preview 4 in this experiment")
    return {"ready": not problems, "device": device, "hardware": hardware,
            "python": sys.executable, "python_version": platform.python_version(),
            "assets": assets, "dependencies": dependencies, "cuda": cuda, "problems": problems, "warnings": warnings,
            "physics_verified": False, "training_started": False}
