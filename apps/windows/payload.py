"""Build an installer archive from explicitly selected files only."""
import hashlib
from pathlib import Path
import shutil
import zipfile
import zlib

PRIVATE = {'.mov', '.mp4', '.avi', '.mkv', '.webm', '.log', '.jpg', '.sqlite3'}


def matches(cache, files):
    """Compare actual bytes, including the model. Timestamps alone are insufficient."""
    try:
        with zipfile.ZipFile(cache) as archive:
            if sorted(archive.namelist()) != sorted(files):
                return False
            for name, path in files.items():
                with path.open("rb") as source, archive.open(name) as cached:
                    if hashlib.file_digest(source, "sha256").digest() != hashlib.file_digest(cached, "sha256").digest():
                        return False
        return True
    except (OSError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error):
        return False


def write_payload(build: Path, files, package: Path, cache: Path | None = None):
    runtime, app = {}, {}
    for path in sorted(files):
        relative = path.relative_to(build)
        name = relative.as_posix()
        if (path.is_symlink() or path.resolve() != build.resolve() / relative
                or path.suffix.lower() in PRIVATE or '..' in relative.parts):
            raise RuntimeError(f"Unexpected private or linked file {path}")
        if name in app or name in runtime:
            raise RuntimeError(f"Duplicate archive member {name}")
        if cache and name.startswith(("python/", "ort/", "app/models/")):
            runtime[name] = path
        else:
            app[name] = path

    if cache:
        if cache.is_symlink():
            raise RuntimeError("The runtime cache cannot be a link")
        if matches(cache, runtime):
            print("Reusing verified runtime archive")
        else:
            print("Compressing runtime archive")
            with zipfile.ZipFile(cache, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
                for name, path in runtime.items():
                    archive.write(path, name)
        shutil.copyfile(cache, package)
    with zipfile.ZipFile(package, "a" if cache else "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for name, path in app.items():
            archive.write(path, name)
    with zipfile.ZipFile(package) as archive:
        if sorted(archive.namelist()) != sorted([*runtime, *app]) or archive.testzip() is not None:
            raise RuntimeError("The installer archive failed verification")
