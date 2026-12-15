"""Build RC Track Studio.app and a disk image for this Mac's architecture.

Needs the Xcode command line tools, uv, and Node.js with npm. Run it with any
Python 3.11 or later. Third-party packages are only used inside the bundle.

    python3 macos/build_studio.py

This script prepares a personal-use build. Review third-party redistribution
and corresponding source requirements before publishing binaries.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "local_data" / "mac-build"
VERSION = "0.3.6"
ARCH = platform.machine()
APP = BUILD / "RC Track Studio.app"
RESOURCES = APP / "Contents/Resources"
PYTHON = RESOURCES / "python"
SITE = PYTHON / "lib/python3.11/site-packages"
IMAGE = BUILD.parent / f"RC-Track-Studio-{VERSION}-macOS-{ARCH}.dmg"
MODEL = ROOT / "models/rf-detr-small/mini-z.onnx"
MACHO = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"}


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def python_runtime():
    """Copy a relocatable CPython from uv without the parts Studio never loads."""
    installs = BUILD / "cpython"
    run("uv", "python", "install", "3.11", "--install-dir", installs, "--no-bin")
    source = next(p for p in sorted(installs.glob("cpython-3.11.*")) if p.is_dir() and not p.is_symlink())
    skip = shutil.ignore_patterns(
        "__pycache__", "test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3",
        "site-packages", "config-3.11-*", "tcl[0-9]*", "tk[0-9]*", "itcl[0-9]*", "thread[0-9]*", "libtcl*", "libtk*",
        "_tkinter*", "libpython*", "pkgconfig", "EXTERNALLY-MANAGED")
    shutil.copytree(source / "lib", PYTHON / "lib", symlinks=True, ignore=skip)
    (PYTHON / "bin").mkdir()
    shutil.copy2(source / "bin/python3.11", PYTHON / "bin/python3.11")
    # uv records its install folder here. Keep the build machine's paths out of the app.
    for config in PYTHON.glob("lib/python3.11/_sysconfigdata_*.py"):
        config.write_text(config.read_text(encoding="utf8").replace(str(source), "/install"), encoding="utf8")
    SITE.mkdir(exist_ok=True)


def packages():
    run("uv", "pip", "install", "--quiet", "--python", PYTHON / "bin/python3.11", "--target", SITE,
        "--only-binary", ":all:", "--link-mode", "copy", "-r", HERE / "requirements.txt")
    shutil.rmtree(SITE / "bin", ignore_errors=True)
    # Omit development utilities, as in the Windows package.
    for folder in (SITE / "onnxruntime").iterdir():
        if folder.is_dir() and folder.name != "capi":
            shutil.rmtree(folder)
    for folder in [*SITE.rglob("tests"), *SITE.rglob("__pycache__")]:
        shutil.rmtree(folder, ignore_errors=True)


def ffmpeg(gpl: Path | None):
    """Bundle the static FFmpeg from the imageio-ffmpeg wheel as a separate program."""
    target = PYTHON / "bin/ffmpeg"
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        run("uv", "pip", "install", "--quiet", "--python", PYTHON / "bin/python3.11", "--target", temp,
            "--only-binary", ":all:", "imageio-ffmpeg>=0.6")
        binary = next(Path(temp).glob("imageio_ffmpeg/binaries/ffmpeg-macos-*"))
        shutil.copy2(binary, target)
        original = binary.name
    target.chmod(0o755)
    notices = RESOURCES / "licenses/ffmpeg"
    notices.mkdir(parents=True)
    info = [subprocess.check_output([target, *a], stderr=subprocess.STDOUT, text=True)
            for a in (["-version"], ["-hide_banner", "-L"])]
    (notices / "BUILD.txt").write_text(
        f"Separate, unmodified executable from the imageio-ffmpeg wheel.\nOriginal file: {original}\n"
        "https://ffmpeg.org/\nhttps://github.com/imageio/imageio-binaries\n\n" + "\n".join(info), encoding="utf8")
    if gpl:
        shutil.copyfile(gpl, notices / gpl.name)
    else:
        print("WARNING: no GPL text found. Pass --gpl before sharing this build.")


def studio():
    """Stage the same server, interface and launcher that the Windows build uses."""
    app = RESOURCES / "app"
    app.mkdir(parents=True)
    shutil.copyfile(ROOT / "windows/entry.py", app / "entry.py")
    for package in ("src", "frontend/dist"):
        for source in (ROOT / package).rglob("*"):
            relative = source.relative_to(ROOT)
            if not source.is_file() or "__pycache__" in source.parts or source.name == ".DS_Store":
                continue
            if package == "src" and (source.suffix not in (".py", ".npz") or "ui" in relative.parts):
                continue
            (app / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, app / relative)
    shutil.copyfile(ROOT / "LICENSE", RESOURCES / "LICENSE")
    shutil.copyfile(HERE / "Getting started.txt", RESOURCES / "Getting started.txt")
    if MODEL.is_file():
        weights = app / "models/rf-detr-small"
        weights.mkdir(parents=True)
        shutil.copyfile(MODEL, weights / MODEL.name)
        (weights / "NOTICE.txt").write_text(
            "RF-DETR Small by Roboflow, https://huggingface.co/Roboflow/rf-detr-small (Apache License 2.0)\n"
            "Source implementation from Hugging Face Transformers, https://github.com/huggingface/transformers\n"
            "Modified for RC Track Studio. Fixed-resolution ONNX export with a local Mini-Z classifier.\n"
            "ONNX Runtime by Microsoft. See its .dist-info folder in python/lib/python3.11/site-packages.\n",
            encoding="utf8")
        # The Windows build takes the Apache text from the Transformers package used for export.
        apache = next((p for pattern in ("runtime/transformers-*.dist-info/licenses/LICENSE",
                                         ".venv*/lib/python3.*/site-packages/transformers-*.dist-info/licenses/LICENSE")
                       for p in ROOT.glob(pattern)), None)
        if apache:
            shutil.copyfile(apache, weights / "Apache-2.0.txt")
        else:
            print("WARNING: no Apache-2.0 text found for the RF-DETR model. Add it before sharing this build.")


def icon():
    iconset = BUILD / "Studio.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    run("swift", HERE / "make_icon.swift", iconset)
    run("iconutil", "-c", "icns", iconset, "-o", RESOURCES / "Studio.icns")


def binaries():
    for path in sorted(APP.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as handle:
                if handle.read(4) in MACHO:
                    yield path


def minimum_macos() -> str:
    """The bundled wheels decide which macOS release can load the app."""
    versions = [(13, 0)]
    for path in binaries():
        info = subprocess.check_output(["xcrun", "vtool", "-arch", ARCH, "-show-build", path], text=True)
        versions += [(int(a), int(b)) for a, b in re.findall(
            r"(?:minos|LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version) (\d+)\.(\d+)", info)]
    return "%d.%d" % max(versions)


def shell(minimum: str):
    (APP / "Contents/MacOS").mkdir(parents=True, exist_ok=True)
    run("xcrun", "swiftc", "-O", "-swift-version", "5", "-target", f"{ARCH}-apple-macos{minimum}",
        HERE / "StudioApp.swift", "-o", APP / "Contents/MacOS/RCTrackStudio")
    with (APP / "Contents/Info.plist").open("wb") as handle:
        plistlib.dump({
            "CFBundleName": "RC Track Studio",
            "CFBundleDisplayName": "RC Track Studio",
            "CFBundleIdentifier": "io.github.xiw019.rc-track-studio",
            "CFBundleExecutable": "RCTrackStudio",
            "CFBundleIconFile": "Studio",
            "CFBundlePackageType": "APPL",
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleDevelopmentRegion": "en",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": minimum,
            "LSApplicationCategoryType": "public.app-category.video",
            "LSMultipleInstancesProhibited": True,
            "NSHighResolutionCapable": True,
            "NSSupportsAutomaticTermination": False,
            "NSSupportsSuddenTermination": False,
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        }, handle)


def sign(identity: str):
    """Sign nested code first. The default ad hoc identity only suits local use."""
    options = ["--force", "--sign", identity]
    if identity != "-":
        options += ["--timestamp", "--options", "runtime"]
    nested = [p for p in binaries() if p.parent != APP / "Contents/MacOS"]
    for start in range(0, len(nested), 100):
        run("codesign", *options, *nested[start:start + 100], stderr=subprocess.DEVNULL)
    run("codesign", *options, APP)
    run("codesign", "--verify", "--deep", "--strict", APP)


def verify():
    """Run the bundled interpreter alone, without this machine's Python or PATH."""
    with tempfile.TemporaryDirectory() as home:
        env = {"PATH": "/usr/bin:/bin", "HOME": home, "TMPDIR": home}
        flags = [] if MODEL.is_file() else ["--without-rf-detr"]
        run(PYTHON / "bin/python3.11", "-I", "-B", "-X", "utf8", RESOURCES / "app/entry.py", "--check", *flags,
            cwd=home, env=env, timeout=120)


def disk_image():
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        run("ditto", APP, Path(temp) / APP.name)
        os.symlink("/Applications", Path(temp) / "Applications")
        shutil.copyfile(HERE / "Getting started.txt", Path(temp) / "Getting started.txt")
        IMAGE.unlink(missing_ok=True)
        run("hdiutil", "create", "-quiet", "-volname", "RC Track Studio", "-srcfolder", temp,
            "-format", "UDZO", IMAGE)


def find_gpl() -> Path | None:
    for prefix in ("/opt/homebrew", "/usr/local"):
        path = Path(prefix) / "opt/ffmpeg/COPYING.GPLv3"
        if path.is_file():
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-web", action="store_true", help="Reuse frontend/dist")
    parser.add_argument("--app-only", action="store_true", help="Do not create the disk image")
    parser.add_argument("--gpl", type=Path, default=find_gpl(), help="GPLv3 text shipped with FFmpeg")
    parser.add_argument("--identity", default="-", help="Developer ID signing identity. The default signs ad hoc.")
    opts = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Run this script on macOS.")
    for tool in ("uv", "npm", "xcrun"):
        if not shutil.which(tool):
            parser.error(f"Install {tool} first.")
    BUILD.mkdir(parents=True, exist_ok=True)
    if not opts.skip_web:
        if not (ROOT / "frontend/node_modules").is_dir():
            run("npm", "ci", cwd=ROOT / "frontend")
        run("npm", "run", "build", cwd=ROOT / "frontend")
    shutil.rmtree(APP, ignore_errors=True)
    RESOURCES.mkdir(parents=True)
    python_runtime()
    packages()
    ffmpeg(opts.gpl)
    studio()
    icon()
    minimum = minimum_macos()
    shell(minimum)
    sign(opts.identity)
    verify()
    if not MODEL.is_file():
        print(f"NOTE: built without car detection. Add {MODEL.relative_to(ROOT)} and rebuild to include it.")
    size = sum(p.lstat().st_size for p in APP.rglob("*")) / 2**20
    print(f"App ready for macOS {minimum} or later ({size:.0f} MiB): {APP}")
    if not opts.app_only:
        disk_image()
        print(f"Disk image: {IMAGE} ({IMAGE.stat().st_size / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
