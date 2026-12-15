"""Stage and test the optional offline RF-DETR engine for a personal Studio build.

Run from the project's x64 Python 3.11 environment after package_runtime.py.
The ZIP contains only ai/ and can be unpacked beside RCTrackStudio.exe.
Do not merge it into the isolated python/ tree. The application adds the
private directory to sys.path at startup.

Copies installed wheel components and their accompanying notices. Review
third-party distribution requirements before publishing binaries.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "local_data" / "win-build"
ARCHIVE = ROOT / "local_data" / "RC-Track-Studio-0.3.0-AI.zip"

# The base installer already has NumPy, typing-extensions, click, colorama,
# anyio, h11 and idna. Never bundle downloaders or extra model caches.
WHEELS = (
    "torch", "torchvision", "pillow", "filelock", "sympy", "mpmath",
    "networkx", "jinja2", "markupsafe", "fsspec", "transformers",
    "huggingface-hub", "packaging", "pyyaml", "regex", "tokenizers",
    "safetensors", "tqdm", "httpx", "httpcore", "certifi",
)


def components():
    """Map only normalized wheel members to source files, skipping scripts."""
    wheels = [ROOT / "runtime", Path(sys.prefix) / "Lib/site-packages"]
    packages = {}
    for obj in metadata.distributions(path=[str(p) for p in wheels]):
        packages.setdefault(obj.name.lower().replace("_", "-"), obj)
    files = {}
    notices = ["RC Track Studio 0.3.0 offline AI components", ""]
    for name in WHEELS:
        dist = packages[name]
        notice = False
        for p in dist.files or ():
            rel = Path(p)
            if rel.anchor or ".." in rel.parts or rel.suffix in {".pyc", ".pyo"}:
                continue
            if rel.parts[0].endswith(".dist-info"):
                if "licenses" in rel.parts or rel.name.startswith(("LICENSE", "NOTICE", "COPYING", "LICENCE")):
                    notice = True
                elif rel.name not in {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt"}:
                    continue
            elif set(rel.parts) & {"tests", "test", "__pycache__", "include"}:
                continue
            elif rel.suffix.lower() not in {".py", ".dll", ".pyd", ".json", ".txt", ".pem", ".jinja", ".categories"}:
                continue
            src = Path(p.locate())
            if not src.is_file() or src.is_symlink() or not any(src.resolve().is_relative_to(folder) for folder in wheels):
                raise ValueError(f"Unexpected package file {src}")
            files[rel] = src
        if not notice and name != "tokenizers":
            raise RuntimeError(f"Missing package notice for {name}.")
        notices.append(f"{dist.name} {dist.version}")
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        rel = Path("models/rf-detr-small") / filename
        if not (ROOT / rel).is_file() or not (ROOT / rel).resolve().is_relative_to(ROOT / "models"):
            raise ValueError(f"Missing local RF-DETR component {rel}")
        files[rel] = ROOT / rel
    notices.extend([
        "Roboflow RF-DETR Small, https://huggingface.co/Roboflow/rf-detr-small",
        "",
        "Original wheel notices accompany their packages in the .dist-info directories.",
        "The tokenizers wheel lists Apache Software License in METADATA but ships no license file.",
        "See https://github.com/huggingface/tokenizers/blob/main/LICENSE and LICENSE-APACHE.txt.",
    ])
    return files, "\n".join(notices) + "\n"


def stage(target: Path) -> list[Path]:
    files, notes = components()
    target.mkdir(exist_ok=True, parents=True)
    if target.is_symlink() or target.resolve() != target:
        raise ValueError("Use a physical ai directory under the build folder.")
    for rel in ("THIRD-PARTY.txt", "LICENSE-APACHE.txt"):
        if (target / rel).is_symlink():
            raise ValueError(f"Linked output file {rel}")
    for rel, src in files.items():
        dst = target / rel
        if dst.is_symlink() or not dst.resolve().is_relative_to(target):
            raise ValueError(f"Unsafe target {dst}")
        if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime_ns == src.stat().st_mtime_ns:
            continue
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(src, dst)
    (target / "THIRD-PARTY.txt").write_text(notes, encoding="utf-8")
    src = next(src for rel, src in files.items() if rel.parts[0].startswith("packaging-") and rel.name == "LICENSE.APACHE")
    shutil.copyfile(src, target / "LICENSE-APACHE.txt")
    return sorted([*files, Path("THIRD-PARTY.txt"), Path("LICENSE-APACHE.txt")])


PROBE = r"""
import os, sys
from pathlib import Path
ai, app = (Path(value).resolve() for value in sys.argv[1:3])
sys.path[:0] = [str(ai), str(app)]
import cv2
import numpy as np
import torch, torchvision, transformers, safetensors
for module in (torch, torchvision, transformers, safetensors):
    assert Path(module.__file__).resolve().is_relative_to(ai)
from src.core.rf_recovery import detector
detector.MODEL_DIR = ai / "models" / "rf-detr-small"
assert detector.available(), "Missing weights or backend"
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Test', device, torch.__version__, transformers.__version__, flush=True)
if sys.argv[3] != 'auto':
    assert device == sys.argv[3]
detect = detector.load_detector(device)
frame = np.zeros((256,256,3), dtype=np.uint8)
frame[119:138, 110:145] = 255
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
candidate = detect(frame, (128,128,1), gray, [np.zeros_like(gray)])
assert candidate and abs(candidate["x"]-128) < 5 and abs(candidate["y"]-128) < 5, candidate
if device == 'cuda':
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() > 1024**2
    print('GPU', torch.cuda.get_device_name())
print('RF-DETR forward pass OK', device, candidate)
"""


def verify(build: Path, app: Path, device: str) -> None:
    env = {k: v for k, v in os.environ.items() if k.upper() in (
        "TEMP", "TMP", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC",
    )}
    py = build / "python"
    env.update(PATH=str(py) + ";" + str(Path(env["SYSTEMROOT"]) / "System32"),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(dir=build, prefix="ai probe ") as tmp:
        env.update(USERPROFILE=tmp, HF_HOME=tmp, LOCALAPPDATA=tmp,
                   USERNAME="StudioProbe", TORCHINDUCTOR_CACHE_DIR=tmp)
        probe = Path(tmp) / "probe.py"
        probe.write_text(PROBE, encoding="utf8")
        result = subprocess.run(
            [str(py / "python.exe"), "-I", "-B", "-X", "utf8", str(probe),
             str(build / "ai"), str(app), device],
            cwd=tmp, env=env, timeout=150, encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        print(result.stdout.encode("ascii", "replace").decode(), flush=True)
        result.check_returncode()


def archive(target: Path, files: list[Path], path: Path) -> None:
    seen = set()
    for rel in files:
        member = "ai/" + rel.as_posix()
        if rel.anchor or ".." in rel.parts or member.casefold() in seen:
            raise ValueError(f"Unsafe archive member {rel}")
        if len(member) > 150:
            raise ValueError("Path too long for Windows extraction.")
        seen.add(member.casefold())
    if path.resolve().is_relative_to(target.resolve()) or path.is_symlink():
        raise ValueError("Choose an archive path outside ai/.")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for rel in files:
            z.write(target / rel, "ai/" + rel.as_posix())
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist())) != len(files) or z.testzip() is not None:
            raise RuntimeError("AI archive failed integrity checks.")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    print("Verified", path, path.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=BUILD)
    parser.add_argument("--app", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32:
        parser.error("Use the project's x64 Python 3.11 environment on Windows.")
    build = args.build.resolve()
    if not args.verify_only:
        files = stage(build / "ai")
        print("Staged", len(files), "files.", flush=True)
    verify(build, args.app.resolve(), "cuda" if args.require_cuda else "auto")
    verify(build, args.app.resolve(), "cpu")
    if not args.stage_only and not args.verify_only:
        archive(build / "ai", files, args.archive)
