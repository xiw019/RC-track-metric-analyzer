"""Shared by the Windows and macOS builds: version, engine staging and the user guide.

Features live in src/ and frontend/. The platform folders only wrap them in a
native window and an installer, so both builds stage the same engine files.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil

APPS = Path(__file__).resolve().parent
ROOT = APPS.parent

# Files that repeat the version because their compiler cannot read VERSION.
# set_version.py rewrites them and tests/test_release.py checks them.
VERSIONED = {
    "apps/windows/StudioApp.cs": [r'AssemblyVersion\("([\d.]+)\.0"\)', r'AssemblyFileVersion\("([\d.]+)\.0"\)'],
    "apps/windows/Setup.cs": [r'AssemblyVersion\("([\d.]+)\.0"\)', r'AssemblyFileVersion\("([\d.]+)\.0"\)',
                              r'internal const string Version = "([\d.]+)";'],
}


def version() -> str:
    """The product version shared by every platform build."""
    value = (ROOT / "VERSION").read_text(encoding="utf8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", value):
        raise ValueError(f"VERSION must look like 1.2.3, not {value!r}")
    return value


def check_versions() -> None:
    """Refuse to build when a hard-coded version disagrees with VERSION."""
    expected, wrong = version(), []
    for name, patterns in VERSIONED.items():
        text = (ROOT / name).read_text(encoding="utf8")
        for pattern in patterns:
            found = re.findall(pattern, text)
            if found != [expected]:
                wrong.append(f"{name}: {pattern} -> {found}")
    if wrong:
        raise ValueError("Run python apps/set_version.py " + expected + "\n" + "\n".join(wrong))


def guide(platform: str) -> str:
    """Getting started.txt: shared steps with the platform's header, device notes and footer."""
    folder = APPS / platform
    steps = (APPS / "guide/steps.txt").read_text(encoding="utf8")
    steps = steps.replace("@DEVICE@\n", (folder / "device.txt").read_text(encoding="utf8"))
    text = (folder / "guide.txt").read_text(encoding="utf8").replace("@STEPS@\n", steps)
    text = text.replace("@VERSION@", version())
    if "@" in re.sub(r"\S+@\S+\.\S+", "", text):
        raise ValueError(f"Unfilled marker in the {platform} guide")
    return text


def stage_engine(app: Path) -> list[Path]:
    """Copy the engine entry point, the Python sources and the built interface into app/."""
    if not (ROOT / "frontend/dist/index.html").is_file():
        raise FileNotFoundError("Build the interface first: npm run build in frontend")
    app.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(APPS / "entry.py", app / "entry.py")
    files = [app / "entry.py"]
    for package in ("src", "frontend/dist"):
        for source in (ROOT / package).rglob("*"):
            if not source.is_file() or "__pycache__" in source.parts or source.name == ".DS_Store":
                continue
            if package == "src" and source.suffix not in (".py", ".npz"):
                continue
            dest = app / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            files.append(dest)
    return files
