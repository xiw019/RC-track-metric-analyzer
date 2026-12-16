"""Saved analysis results share their source video and keep their own overhead image."""
import json
import os
import re
import secrets
import time
from zipfile import ZipFile, BadZipFile, ZIP_DEFLATED

from fastapi import Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field


class SessionTitle(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")


def stamp(path):
    try:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]
    except FileNotFoundError:
        return None


def _store(target, meta, result, bird):
    temporary = target.with_suffix(".tmp")
    try:
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=2) as archive:
            for name, data in (("metadata", meta), ("results", result)):
                archive.writestr(name + ".json", json.dumps(data, allow_nan=False, separators=(",", ":")))
            if bird:
                archive.writestr("bird.jpg", bird)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def register_saved_sessions(app, user, videos_dir, listing, video, result_for, lock, jobs):
    def directory(owner):
        return videos_dir(owner).parent / "sessions"

    def read(owner, key, part):
        if not re.fullmatch(r"[a-f0-9]{24}", key):
            raise HTTPException(404, "Session not found.")
        path = directory(owner) / (key + ".zip")
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Session not found.")
        try:
            with ZipFile(path) as archive:
                return archive.read(part)
        except (BadZipFile, KeyError, OSError) as exc:
            raise HTTPException(422, "Could not read this saved session.") from exc

    @app.get("/api/sessions")
    def list_saved(username=Depends(user)):
        items = []
        for path in directory(username).glob("*.zip"):
            try:
                items.append(json.loads(read(username, path.stem, "metadata.json")))
            except (HTTPException, ValueError):
                continue
        return sorted(items, key=lambda s: s["created"], reverse=True)

    @app.get("/api/sessions/{key}")
    def open_saved(key: str, username=Depends(user)):
        meta = json.loads(read(username, key, "metadata.json"))
        source = listing(username).get(meta["video_id"])
        return dict(metadata=meta, available=bool(source and stamp(source) == meta["source"]),
                    result=json.loads(read(username, key, "results.json")))

    @app.get("/api/sessions/{key}/bird.jpg")
    def saved_overhead(key: str, username=Depends(user)):
        return Response(read(username, key, "bird.jpg"), media_type="image/jpeg")

    @app.post("/api/videos/{video_id}/sessions", status_code=201)
    def save(video_id: str, body: SessionTitle, username=Depends(user)):
        source = video(username, video_id)
        folder = videos_dir(username).parent / "studio" / video_id

        def revision():
            with lock:
                if any(j["_user"] == username and j["video_id"] == video_id
                       and j["status"] in ("queued", "running") for j in jobs.values()):
                    raise HTTPException(409, "Finish tracking before saving.")
                return [stamp(source), *(stamp(folder / name) for name in (
                    "tracks.json", "calibration.json", "timing.json", "lens.json", "floor.json"))]

        before = revision()
        result = result_for(username, video_id)
        key = secrets.token_hex(12)
        bird = None
        if result.get("bird"):
            image = result["bird"]["image"]
            match = re.fullmatch(r"/api/videos/[a-f0-9]{24}/bird/([a-f0-9]{24})\.jpg", image)
            if not match:
                raise HTTPException(409, "Refresh the overhead view before saving.")
            try:
                bird = (folder / ("bird-" + match[1] + ".jpg")).read_bytes()
            except OSError as exc:
                raise HTTPException(409, "Refresh the overhead view before saving.") from exc
            result["bird"]["image"] = "/api/sessions/" + key + "/bird.jpg"
        if before != revision():
            raise HTTPException(409, "The recording changed. Reopen it before saving.")
        meta = dict(id=key, name=body.name, created=time.time(), video_id=video_id,
                    recording=source.name, source=before[0], version=1,
                    cars=len(result["cars"]), laps=sum(len(c["laps"]) for c in result["cars"]))
        try:
            directory(username).mkdir(parents=True, exist_ok=True)
            _store(directory(username) / (key + ".zip"), meta, result, bird)
        except (OSError, ValueError) as exc:
            raise HTTPException(500, "Session could not be saved. Check free disk space.") from exc
        return meta
