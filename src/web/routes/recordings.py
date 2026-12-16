from __future__ import annotations

import hashlib
import secrets
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse

from ...core.bird import file_key, read_optional
from ...core.lens_calibration import calibrate_video
from ..camera import camera_info
from ..preview import frames_match, make_preview, normalise_video, preview_ready
from ..schemas import RecordingFolder
from ..services import media
from ..services.recording_store import VIDEO_EXTENSIONS, RecordingStore


def register_recordings(app: FastAPI, user, store: RecordingStore):
    def recording_folders(path):
        # A damaged index must neither hide recordings nor be overwritten.
        try:
            names = read_optional(path) if path.exists() else {}
        except (OSError, ValueError):
            return None
        if isinstance(names, dict) and all(isinstance(v, str) for v in names.values()):
            return names
        return None

    current_user = Depends(user)

    @app.get('/api/videos')
    def list_videos(username=current_user):
        rows = [(key, path.name, path.stat()) for key, path in store.listing(username).items()]
        rows.sort(key=lambda row: row[2].st_mtime, reverse=True)
        if store.require_run:
            return [{'id': key, 'name': name} for key, name, _ in rows]
        with store.lock:
            folders = recording_folders(store.videos_dir(username).parent / 'folders.json') or {}
        studio = store.data_root / 'users' / username / 'studio'
        return [
            {
                'id': key,
                'name': name,
                'size': stat.st_size,
                'folder': folders.get(key, ''),
                'modified': stat.st_mtime,
                'tracked': (studio / key / 'tracks.json').is_file(),
            }
            for key, name, stat in rows
        ]

    @app.put('/api/videos/{video_id}/folder')
    def set_recording_folder(video_id: str, body: RecordingFolder, username=current_user):
        # Names are display labels. Moving a video would invalidate its saved analysis.
        store.video(username, video_id)
        path = store.videos_dir(username).parent / 'folders.json'
        name = '' if body.name.casefold() == 'ungrouped' else body.name
        with store.lock:
            folders = recording_folders(path)
            if folders is None:
                raise HTTPException(409, 'Check folders.json before changing recording folders.')
            if name:
                folders[video_id] = name
            else:
                folders.pop(video_id, None)
            store.atomic_json(path, folders)
        return {'id': video_id, 'folder': name}

    @app.post('/api/videos')
    def upload(file: UploadFile, username=current_user):
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(415, 'Use MP4, MOV, AVI, MKV or WebM.')
        safe_name = Path(file.filename.replace('\\', '/')).name
        path = store.videos_dir(username) / f'{secrets.token_hex(4)}_{safe_name}'
        total = 0
        try:
            with path.open('wb') as dest:
                while chunk := file.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 512 * 1024**2:
                        raise HTTPException(413, 'Recording limit is 512 MB.')
                    dest.write(chunk)
            meta = media.video_metadata(path)
            if not frames_match(path):
                # Trimmed phone clips count hidden frames. Keep one frame
                # number per shown picture so seeking and timing agree.
                path = normalise_video(path)
                meta = media.video_metadata(path)
        except Exception as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(422, 'Cannot read recording. Try another video codec.') from exc
        finally:
            file.file.close()
        return dict(id=hashlib.sha256(path.name.encode()).hexdigest()[:24], name=path.name, **meta)

    @app.get('/api/videos/{video_id}')
    def info(video_id: str, username=current_user):
        path, view = store.recording(username, video_id)
        try:
            meta = media.video_metadata(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        cal = store.calibration(username, video_id)
        folder = store.artifact(username, video_id, 'tracks.json').parent
        timing = None if cal else store.timing_line(username, video_id)
        grid = read_optional(folder / 'floor.json')
        return dict(
            id=video_id,
            name=path.name,
            **meta,
            **(dict(source_start=view.first, source_end=view.last) if view else {}),
            calibration=cal.model_dump() if cal else None,
            timing=timing.model_dump() if timing else None,
            grid=grid['shape'] if grid and grid.get('file') == file_key(path) else None,
            lens=read_optional(folder / 'lens.json'),
            tracked=store.artifact(username, video_id, 'tracks.json').exists(),
            camera=camera_info(path),
        )

    def reset_mask(username, video_id):
        cal = store.calibration(username, video_id)
        if cal and (cal.drive_mask or cal.limits_checked):
            # A new lens changes the floor projection. Detect the limits again.
            cal.drive_mask = None
            cal.limits_checked = False
            store.atomic_json(store.artifact(username, video_id, 'calibration.json'), cal.model_dump())

    @app.post('/api/videos/{video_id}/lens')
    def save_lens(video_id: str, file: UploadFile, username=current_user):
        path = store.artifact(username, video_id, 'lens.json')
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(415, 'Choose an MP4, MOV, AVI, MKV, or WebM calibration video.')
        meta = media.video_metadata(store.video(username, video_id))
        temp = path.with_name('cal-' + secrets.token_hex(10) + suffix)
        try:
            with temp.open('xb') as dst:
                while chunk := file.file.read(1024 * 1024):
                    if dst.tell() + len(chunk) > 512 * 1024**2:
                        raise HTTPException(413, 'The calibration video must be 512 MB or smaller.')
                    dst.write(chunk)
            lens = calibrate_video(temp, meta['width'], meta['height'])
            with store.lock:
                store.atomic_json(path, lens)
                reset_mask(username, video_id)
            return lens
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except cv2.error as exc:
            raise HTTPException(
                422, 'Calibration failed. Use a clear video of the checkerboard from several angles.'
            ) from exc
        finally:
            file.file.close()
            temp.unlink(missing_ok=True)

    @app.delete('/api/videos/{video_id}/lens')
    def clear_lens(video_id: str, username=current_user):
        with store.lock:
            store.artifact(username, video_id, 'lens.json').unlink(missing_ok=True)
            reset_mask(username, video_id)

    @app.get('/api/videos/{video_id}/bird/{key}.jpg')
    def bird_image(video_id: str, key: str, username=current_user):
        if len(key) != 24 or any(c not in '0123456789abcdef' for c in key):
            raise HTTPException(404)
        path = store.artifact(username, video_id, f'bird-{key}.jpg')
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(
            path, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=3600'}
        )

    @app.get('/api/videos/{video_id}/preview')
    def preview(video_id: str, username=current_user):
        path = store.video(username, video_id)
        try:
            out = store.artifact(username, video_id, 'preview.mp4')
            # Only a completed encode is published at this path. A range request
            # can read it while the encoder is busy with a different recording.
            if not preview_ready(path, out):
                make_preview(path, out, media.video_metadata(path), app.state.stop_previews)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, 'Use the original frame preview.') from exc
        return FileResponse(out, media_type='video/mp4', headers={'Cache-Control': 'private, max-age=3600'})

    @app.get('/api/videos/{video_id}/frames/{index}')
    def frame(video_id: str, index: int, username=current_user):
        path = store.video(username, video_id)
        meta = media.video_metadata(path)
        if not 0 <= index < meta['frames']:
            raise HTTPException(422, 'Frame is outside the recording.')
        try:
            image = media.read_frame(path, index)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise HTTPException(500, 'Frame encoding failed.')
        return Response(
            encoded.tobytes(), media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=300'}
        )
