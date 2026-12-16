"""Local authenticated API for the React workspace (one process / one worker)."""
from __future__ import annotations
import asyncio
import csv
import hashlib
import io
import json
import math
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

from ..auth import UserManager
from ..core.hybrid_tracker import HybridSingleObjectTracker
from ..core.motion_lock import MotionLock
from ..core.homography import HomographyTransform, RectangleSpec
from ..core.lap_detector import LapDetector
from ..core.chrono import analyse_race
from ..core.bird import FloorProjection, TrackPlane, acceleration, file_key, read_optional
from ..core.tile_fit import fit_tiles, inspect_tiles
from ..core.seam_detection import detect_seams
from ..core.grid_detection import detect_grid, grid_attempts, grid_views
from ..core.lens_calibration import calibrate_video
from ..core.rf_recovery import available
from ..core.rf_recovery.search import reference_frames
from ..core.acceleration import probe_device
from ..core.drivable import DriveMask, drive_guard, mask_origin
from ..core.track_limits import detect_limits
from ..core.joint_tracker import JointTracker
from ..core.frame_reader import median_background, read_frames, tracking_frames
from ..core.traffic import TrafficTracker
from ..core.refinement import find_cars, review_gaps
from .preview import frames_match, make_preview, normalise_video, preview_ready
from .camera import camera_info

ROOT = Path(__file__).resolve().parents[2]
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}

class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=20)
    password: str = Field(min_length=1, max_length=256)

class CarName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=40, pattern=r'^[^\x00-\x1f\x7f]+$')


class RecordingFolder(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    name: str = Field(max_length=60, pattern=r'^[^\x00-\x1f\x7f/\\]*$')


class Car(CarName):
    id: int = Field(ge=1, le=99)
    bbox: tuple[float, float, float, float]

class AnalysisOptions(BaseModel):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    rf_detr: bool = True
    bidirectional: bool = True


class TrackRequest(AnalysisOptions):
    frame: int = Field(ge=0, strict=True)
    # Inclusive source frame numbers keep playback and exported times in sync.
    end_frame: int | None = Field(default=None, ge=1, strict=True)
    cars: list[Car] = Field(min_length=1, max_length=6)
    rf_detr: bool = False
    keep_prefix: bool = False
    learn_appearance: bool = True

class OverheadLine(BaseModel):
    """Endpoints in floor metres, independent of the current map crop."""
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    plane_key: str = Field(pattern='^[0-9a-f]{24}$')
    finish: list[tuple[float, float]] = Field(max_length=2)


class TimingLine(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    finish: list[tuple[float, float]] = Field(max_length=2)
    finish_reference: int = Field(default=0, ge=0)

    def validate_line(self, meta):
        if self.finish_reference >= meta['frames']:
            raise HTTPException(422, 'The finish frame is outside the video range.')
        if len(self.finish) not in (0, 2):
            raise HTTPException(422, 'A finish line needs two endpoints.')
        if any(not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x, y in self.finish):
            raise HTTPException(422, 'Points must be inside the video.')
        if self.finish and math.dist(*self.finish) < 2:
            raise HTTPException(422, 'Finish line endpoints must be distinct.')


class Calibration(TimingLine):
    points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width: float = Field(gt=0, le=1000)
    height: float = Field(gt=0, le=1000)
    finish: list[tuple[float, float]] = Field(default_factory=list, max_length=2)
    reference: int = Field(default=0, ge=0)
    use_grid: bool = True
    drive_mask: DriveMask | None = None
    tile_points: list[tuple[float,float,int,int]] | None = Field(default=None, min_length=12, max_length=96)


def video_metadata(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode this recording.')
        count, fps, width, height = (cap.get(k) for k in (
            cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if count < 1 or fps <= 0 or width < 1 or height < 1 or not all(map(math.isfinite, (count, fps, width, height))):
            raise ValueError('Recording has invalid timing or dimensions.')
        return dict(frames=int(count), fps=fps, width=int(width), height=int(height), duration=count/fps)
    finally:
        cap.release()


def tracked_range(result: dict) -> tuple[int, int]:
    # Older results may only have the bounds on the samples themselves.
    rows = result['cars'][0]['samples']
    return result.get('start_frame', rows[0]['frame']), result.get('end_frame', rows[-1]['frame'])


def read_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError('Cannot seek to the requested frame.')
        ok, frame = cap.read()
        if not ok:
            raise ValueError('Frame could not be decoded.')
        return frame
    finally:
        cap.release()


def matrix_for(cal: Calibration) -> np.ndarray:
    points = np.array(cal.points, dtype=np.float32)
    if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 4:
        raise ValueError('Select four distinct corners around a rectangle, in order.')
    transform = HomographyTransform(resolution=100)
    transform.image_points = cal.points
    ok, message = transform.compute(RectangleSpec(cal.width, cal.height))
    if not ok:
        raise ValueError(message)
    return transform.matrix


def analyse(result: dict, cal: Calibration | None, plane: TrackPlane | None = None,
            *, timing: TimingLine | None = None) -> dict:
    """Estimate speed only across contiguous measured samples; never bridge occlusion."""
    # Copy the records we annotate. A failed projection can retry on the raw samples.
    output = dict(result, cars=[dict(car, samples=[row.copy() for row in car['samples']])
                                for car in result['cars']])
    fps = result['video']['fps']
    matrix = matrix_for(cal) if cal else None
    line = cal or timing
    finish = plane.finish if plane else line.finish if line else []
    if timing and not cal:
        output['timing'] = timing.model_dump()
    def project(row, frame):
        if plane:
            return plane.world((row['x'], row['y']), frame)
        if matrix is None:
            return None
        vec = matrix @ np.array([row['x'], row['y'], 1.0])
        if abs(vec[2]) < 1e-9:
            return None
        point = vec[:2] / vec[2] / 100  # Homography uses 100 pixels per metre.
        return point.tolist() if np.all(np.isfinite(point)) else None
    for car in output['cars']:
        measured_window = []
        previous = None
        speeds = []
        distance = 0.0
        for row in car['samples']:
            row['speed'] = None
            row['world'] = None if row.get('state') == 'lost' else project(row, row['frame'])
            if 'recovery' in row:
                recovery = row['recovery']
                row['recovery'] = dict(recovery, world=project(recovery, row['frame']))
            if matrix is not None:
                if row['observed'] and row['world'] is not None:
                    point = row['world']
                    if previous and row['frame'] == previous[0] + 1 and row.get('state') != 'corrected':
                        distance += math.dist(point, previous[1])
                    else:
                        measured_window = []
                    measured_window.append((row['frame'], point))
                    measured_window = measured_window[-5:]
                    if len(measured_window) >= 2:
                        first = measured_window[0]
                        row['speed'] = math.dist(point, first[1]) * fps / (row['frame'] - first[0]) * 3.6
                        speeds.append(row['speed'])
                    previous = (row['frame'], point)
                else:
                    previous = None
                    measured_window = []
        laps = []
        acceleration(car['samples'], fps)
        if len(finish) == 2:
            detector = LapDetector(*finish)
            laps = detector.detect_session_laps(car['samples'], fps, world=plane is not None)
        best = min(laps, key=lambda lap: lap.lap_time, default=None)
        car['laps'] = [asdict(lap) for lap in laps]
        car['stats'] = dict(top_speed=max(speeds) if speeds else None,
                            best_lap_number=best.lap_number if best else None,
                            best_lap_time=best.lap_time if best else None,
                            best_lap_estimated=best.estimated if best else None,
                            average_speed=float(np.mean(speeds)) if speeds else None,
                            measured_distance=distance if cal else None,
                            observed_fraction=sum(s['observed'] for s in car['samples']) / max(1, len(car['samples'])))
    output['chrono'] = analyse_race(output['cars'], fps)
    output['calibration'] = cal.model_dump() if cal else None
    return output


def create_api(data_root: Path | None = None, users_file: Path | None = None, frontend_dir: Path | None = None,
               *, desktop: bool = False, serve_frontend: bool = True) -> FastAPI:
    if desktop and (users_file or data_root):
        raise ValueError('Desktop mode uses its own isolated directory.')
    data_root = (Path(os.environ.get('RC_STUDIO_DATA', ROOT / 'local_data')) if desktop
                 else Path(data_root or ROOT / 'data'))
    manager = None if desktop else UserManager(str(users_file or data_root / 'users.json'))
    sessions: dict[str, tuple[str, float]] = {}
    jobs: dict[str, dict] = {}
    lock = threading.Lock()
    projection_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-track')

    @asynccontextmanager
    async def lifespan(app):
        yield
        for job in jobs.values():
            job['_cancel'].set()
        executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title='RC Track Studio', lifespan=lifespan)
    app.state.stop_previews = threading.Event()

    @app.middleware('http')
    async def local_origin(request: Request, call_next):
        # Same-origin cookies only. No permissive CORS or public listener.
        if desktop:
            if (not request.client or request.client.host not in {'127.0.0.1', '::1'}
                    or request.url.hostname not in {'127.0.0.1', 'localhost'}
                    or request.headers.get('sec-fetch-site') in {'cross-site','same-site'} and request.url.path != '/'):
                return Response('This workspace is local only.', status_code=403)
        origin = request.headers.get('origin')
        if request.method not in {'GET', 'HEAD', 'OPTIONS'} and origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            return Response('Cross-origin request rejected', status_code=403)
        response = await call_next(request)
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
        return response

    def user(request: Request) -> str:
        if desktop:
            return 'local'
        token = request.cookies.get('rc_session', '')
        session = sessions.get(token)
        if not session or session[1] < time.time():
            sessions.pop(token, None)
            raise HTTPException(401, 'Sign in to your workspace.')
        return session[0]

    def videos_dir(username):
        path = data_root / 'users' / username / 'videos'
        path.mkdir(parents=True, exist_ok=True)
        return path

    def listing(username):
        return {hashlib.sha256(p.name.encode()).hexdigest()[:24]: p for p in videos_dir(username).iterdir()
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in VIDEO_EXTENSIONS}

    def video(username, video_id):
        path = listing(username).get(video_id)
        if path is None:
            raise HTTPException(404, 'Recording not found.')
        return path

    def artifact(username, video_id, name):
        video(username, video_id)
        path = data_root / 'users' / username / 'studio' / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path / name

    def atomic_json(path, value):
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        temp.replace(path)

    def calibration(username, video_id):
        path = artifact(username, video_id, 'calibration.json')
        return Calibration.model_validate_json(path.read_text()) if path.exists() else None

    def timing_line(username, video_id):
        path = artifact(username, video_id, 'timing.json')
        return TimingLine.model_validate_json(path.read_text()) if path.exists() else None

    @app.post('/api/login')
    def login(body: Credentials, response: Response):
        if manager is None:
            raise HTTPException(404, 'Desktop mode has no account store.')
        with lock:
            ok, message, _ = manager.login(body.username, body.password)
        if not ok:
            raise HTTPException(401, 'Invalid username or password.')
        token = secrets.token_urlsafe(32)
        sessions[token] = (body.username, time.time() + 12 * 3600)
        response.set_cookie('rc_session', token, httponly=True, samesite='strict', max_age=12*3600)
        return {'username': body.username}

    @app.get('/api/me')
    def me(username=Depends(user)):
        return {'username': username, 'desktop': desktop, 'rf_detr': available()}

    @app.get('/api/device')
    def device_info(username=Depends(user)):
        return probe_device()

    @app.get('/api/health')
    def health():
        return {'app': 'RC Track Studio', 'desktop': desktop}

    @app.post('/api/logout')
    def logout(request: Request, response: Response):
        sessions.pop(request.cookies.get('rc_session', ''), None)
        response.delete_cookie('rc_session')
        return {'ok': True}

    def recording_folders(path):
        # A damaged index must neither hide recordings nor be overwritten.
        try:
            names = read_optional(path) if path.exists() else {}
        except (OSError, ValueError):
            return None
        if isinstance(names, dict) and all(isinstance(v, str) for v in names.values()):
            return names
        return None

    @app.get('/api/videos')
    def list_videos(username=Depends(user)):
        with lock:
            folders = recording_folders(videos_dir(username).parent / 'folders.json') or {}
        rows = [(key, path.name, path.stat()) for key, path in listing(username).items()]
        rows.sort(key=lambda row: row[2].st_mtime, reverse=True)
        return [dict(id=key, name=name, size=stat.st_size, folder=folders.get(key, ''))
                for key, name, stat in rows]

    @app.put('/api/videos/{video_id}/folder')
    def set_recording_folder(video_id: str, body: RecordingFolder, username=Depends(user)):
        # Names are display labels. Moving a video would invalidate its saved analysis.
        video(username, video_id)
        path = videos_dir(username).parent / 'folders.json'
        name = '' if body.name.casefold() == 'ungrouped' else body.name
        with lock:
            folders = recording_folders(path)
            if folders is None:
                raise HTTPException(409, 'Check folders.json before changing recording folders.')
            if name:
                folders[video_id] = name
            else:
                folders.pop(video_id, None)
            atomic_json(path, folders)
        return {'id': video_id, 'folder': name}

    @app.post('/api/videos')
    def upload(file: UploadFile, username=Depends(user)):
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(415, 'Use MP4, MOV, AVI, MKV or WebM.')
        safe_name = Path(file.filename.replace('\\', '/')).name
        path = videos_dir(username) / f'{secrets.token_hex(4)}_{safe_name}'
        total = 0
        try:
            with path.open('wb') as dest:
                while chunk := file.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 512 * 1024**2:
                        raise HTTPException(413, 'Recording limit is 512 MB.')
                    dest.write(chunk)
            meta = video_metadata(path)
            if not frames_match(path):
                # Trimmed phone clips count hidden frames. Keep one frame
                # number per shown picture so seeking and timing agree.
                path = normalise_video(path)
                meta = video_metadata(path)
        except Exception as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(422, 'Cannot read recording. Try another video codec.') from exc
        finally:
            file.file.close()
        return dict(id=hashlib.sha256(path.name.encode()).hexdigest()[:24], name=path.name, **meta)

    @app.get('/api/videos/{video_id}')
    def info(video_id: str, username=Depends(user)):
        path = video(username, video_id)
        try:
            meta = video_metadata(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        cal = calibration(username, video_id)
        folder = artifact(username, video_id, 'tracks.json').parent
        timing = None if cal else timing_line(username, video_id)
        grid = read_optional(folder/'floor.json')
        return dict(id=video_id, name=path.name, **meta, calibration=cal.model_dump() if cal else None,
                    timing=timing.model_dump() if timing else None,
                    grid=grid['shape'] if grid and grid.get('file') == file_key(path) else None,
                    lens=read_optional(folder/'lens.json'),
                    tracked=artifact(username, video_id, 'tracks.json').exists(), camera=camera_info(path))

    def reset_mask(username, video_id):
        cal = calibration(username, video_id)
        if cal and cal.drive_mask:
            cal.drive_mask = None
            atomic_json(artifact(username, video_id, 'calibration.json'), cal.model_dump())

    @app.post('/api/videos/{video_id}/lens')
    def save_lens(video_id: str, file: UploadFile, username=Depends(user)):
        path = artifact(username, video_id, 'lens.json')
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(415, 'Choose an MP4, MOV, AVI, MKV, or WebM calibration video.')
        meta = video_metadata(video(username, video_id))
        temp = path.with_name('cal-' + secrets.token_hex(10) + suffix)
        try:
            with temp.open('xb') as dst:
                while chunk := file.file.read(1024*1024):
                    if dst.tell() + len(chunk) > 512 * 1024**2:
                        raise HTTPException(413, 'The calibration video must be 512 MB or smaller.')
                    dst.write(chunk)
            lens = calibrate_video(temp, meta['width'], meta['height'])
            with lock:
                atomic_json(path, lens)
                reset_mask(username, video_id)
            return lens
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except cv2.error as exc:
            raise HTTPException(422, 'Calibration failed. Use a clear video of the checkerboard from several angles.') from exc
        finally:
            file.file.close()
            temp.unlink(missing_ok=True)

    @app.delete('/api/videos/{video_id}/lens')
    def clear_lens(video_id: str, username=Depends(user)):
        with lock:
            artifact(username, video_id, 'lens.json').unlink(missing_ok=True)
            reset_mask(username, video_id)

    @app.get('/api/videos/{video_id}/bird/{key}.jpg')
    def bird_image(video_id: str, key: str, username=Depends(user)):
        if len(key) != 24 or any(c not in '0123456789abcdef' for c in key):
            raise HTTPException(404)
        path = artifact(username, video_id, f'bird-{key}.jpg')
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type='image/jpeg', headers={'Cache-Control':'private, max-age=3600'})

    @app.get('/api/videos/{video_id}/preview')
    def preview(video_id: str, username=Depends(user)):
        path = video(username, video_id)
        try:
            out = artifact(username, video_id, 'preview.mp4')
            # Only a completed encode is published at this path. A range request
            # can read it while the encoder is busy with a different recording.
            if not preview_ready(path, out):
                make_preview(path, out, video_metadata(path), app.state.stop_previews)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, 'Use the original frame preview.') from exc
        return FileResponse(out, media_type='video/mp4', headers={'Cache-Control':'private, max-age=3600'})

    @app.get('/api/videos/{video_id}/frames/{index}')
    def frame(video_id: str, index: int, username=Depends(user)):
        path = video(username, video_id)
        meta = video_metadata(path)
        if not 0 <= index < meta['frames']:
            raise HTTPException(422, 'Frame is outside the recording.')
        try:
            image = read_frame(path, index)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise HTTPException(500, 'Frame encoding failed.')
        return Response(encoded.tobytes(), media_type='image/jpeg', headers={'Cache-Control':'private, max-age=300'})

    @app.post('/api/videos/{video_id}/calibration/inspect')
    def inspect_calibration(video_id: str, body: Calibration, username=Depends(user)):
        path = video(username, video_id)
        meta = video_metadata(path)
        folder = artifact(username, video_id, 'calibration.json').parent
        grid = read_optional(folder/'floor.json') if body.use_grid else None
        if grid and grid.get('file') != file_key(path):
            grid = None
        marks = grid.get('intersections') if grid else body.tile_points
        reference = 0 if grid else body.reference
        if not marks or reference >= meta['frames']:
            raise HTTPException(422, 'Select a track grid or mark at least 12 tile corners.')
        try:
            return inspect_tiles(marks, (meta['width'], meta['height']), reference,
                                 read_optional(folder/'lens.json'), grid['shape'] if grid else None)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not inspect the projection. Check the tile coordinates.')

    @app.post('/api/videos/{video_id}/calibration/detect')
    def detect_calibration(video_id: str, body: Calibration, username=Depends(user)):
        path = video(username, video_id)
        meta = video_metadata(path)
        counts = (2*body.width, 2*body.height)
        if not all(n.is_integer() and 1 <= n <= 64 for n in counts):
            raise HTTPException(422, 'Use 1 to 64 whole tiles per side for automatic detection.')
        if body.reference >= meta['frames'] or any(
                not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x, y in body.points):
            raise HTTPException(422, 'Mark the four corners within a single video frame.')
        try:
            matrix_for(body)
            frame = read_frame(path, body.reference)
            return dict(points=detect_seams(frame, body.points, int(counts[0]), int(counts[1])))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            raise HTTPException(422, 'Could not detect tile seams. Try a larger rectangle.')

    def propose_grid(username, video_id, reference, dotted, cancel):
        path = video(username, video_id)
        meta = video_metadata(path)
        if not 0 <= reference < meta['frames']:
            raise HTTPException(422, 'The calibration frame is outside the video range.')
        try:
            size = (meta['width'], meta['height'])
            lens = read_optional(artifact(username, video_id, 'lens.json'))
            views = grid_views(path, reference, meta['frames'], cancel=cancel)
            for image, pattern in grid_attempts(views, dotted, cancel=cancel):
                try:
                    found = detect_grid(image, dotted=pattern, cancel=cancel)
                    if found is None:
                        continue
                    preview = inspect_tiles(found['tile_points'], size, reference, lens)
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue  # includes a singular fit: try the next image
                return dict(points=found['points'], width=found['cols']/2, height=found['rows']/2,
                            reference=reference, tile_points=found['tile_points'], fit=preview['fit'],
                            inspection=preview)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except (cv2.error, np.linalg.LinAlgError):
            pass
        if cancel.is_set():
            return Response(status_code=204)
        raise HTTPException(422, 'No reliable grid found. Mark four corners or try another frame.')

    @app.post('/api/videos/{video_id}/calibration/auto')
    async def auto_calibration(request: Request, video_id: str, reference: int = 0,
                               dotted: bool | None = None, username=Depends(user)):
        """Return a draft only. Stop the search when the driver switches to manual setup."""
        cancel = threading.Event()

        # This route has no body. Wait for the disconnect through the middleware
        # while OpenCV works, since an immediate poll can miss a queued event.
        async def watch_connection():
            while True:
                message = await request.receive()
                if message['type'] == 'http.disconnect':
                    cancel.set()
                    return

        watcher = asyncio.create_task(watch_connection())
        try:
            return await asyncio.to_thread(propose_grid, username, video_id, reference, dotted, cancel)
        finally:
            cancel.set()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    @app.put('/api/videos/{video_id}/timing')
    def save_timing(video_id: str, body: TimingLine, username=Depends(user)):
        body.validate_line(video_metadata(video(username, video_id)))
        with lock:
            if calibration(username, video_id):
                raise HTTPException(409, 'Edit the finish line in the saved calibration.')
            atomic_json(artifact(username, video_id, 'timing.json'), body.model_dump())
        return body

    def suggest_limits(plane):
        try:
            return detect_limits(read_frame(plane.video, plane.reference), plane)
        except (ValueError, OSError, HTTPException, cv2.error, np.linalg.LinAlgError):
            return None

    @app.put('/api/videos/{video_id}/calibration')
    def save_calibration(video_id: str, body: Calibration, auto_limits: bool = False, username=Depends(user)):
        meta = video_metadata(video(username, video_id))
        body.validate_line(meta)
        if body.reference >= meta['frames']:
            raise HTTPException(422, 'The calibration frame is outside the video range.')
        if any(not (0 <= x < meta['width'] and 0 <= y < meta['height']) for x,y in body.points):
            raise HTTPException(422, 'Points must be inside the video.')
        try:
            matrix_for(body)
            if body.tile_points is not None:
                if body.use_grid:
                    raise ValueError('Turn off the preset grid to use custom tile points.')
                tile, width, height = np.asarray(body.tile_points), 2*body.width, 2*body.height
                if (not np.allclose(tile[:4,:2],body.points,atol=.01)
                        or not np.allclose(tile[:4,2:],[[0,0],[width,0],[width,height],[0,height]])):
                    raise ValueError('The first four points must match the selected tile rectangle.')
                fit_tiles(body.tile_points, (meta['width'],meta['height']),
                          read_optional(artifact(username,video_id,'lens.json')))
        except cv2.error as exc:
            raise HTTPException(422, 'Could not fit these seams. Check the marked points.') from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        folder = artifact(username, video_id, 'calibration.json').parent
        suggestion = None
        if auto_limits and not body.drive_mask:
            try:
                plane = FloorProjection(video(username, video_id), folder, body, matrix_for(body))
                suggestion = suggest_limits(plane)
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError):
                pass  # Optional limits must never prevent a valid calibration.
        with lock:
            old = calibration(username, video_id)
            if not old and auto_limits and not body.drive_mask:
                body.drive_mask = suggestion
            elif old and auto_limits and not body.drive_mask:
                body.drive_mask = old.drive_mask
            if old and old.drive_mask and body.drive_mask == old.drive_mask:
                projection = ('points','width','height','reference','tile_points','use_grid')
                if any(getattr(old, k) != getattr(body, k) for k in projection):
                    body.drive_mask = None
            atomic_json(artifact(username, video_id, 'calibration.json'), body.model_dump())
        return body

    def public_job(job):
        return {k:v for k,v in job.items() if not k.startswith('_')}

    def tracking_guard(username, video_id, path, frame_range):
        cal = calibration(username, video_id)
        if not cal or not cal.drive_mask:
            return None
        with projection_lock:
            plane = TrackPlane(path, artifact(username, video_id, 'calibration.json').parent,
                               cal, matrix_for(cal), frame_range=frame_range)
        return drive_guard(plane, cal.drive_mask)

    @app.post('/api/videos/{video_id}/find')
    def suggest(video_id: str, frame: int, device: Literal["auto","cpu","cuda"] = "auto",
                start_frame: int = 0, end_frame: int | None = None,
                username=Depends(user)):
        path = video(username, video_id)
        if not available():
            raise HTTPException(422, 'RF-DETR is unavailable.')
        meta = video_metadata(path)
        last = meta['frames'] - 1 if end_frame is None else end_frame
        if not 0 <= start_frame <= frame < last < meta['frames']:
            raise HTTPException(422, 'Choose a frame before the end of the analysis range.')

        def locate():
            image = read_frame(path, frame)
            indices = reference_frames(frame, start_frame, last, meta['fps'])
            backgrounds = [cv2.cvtColor(read_frame(path, idx), cv2.COLOR_BGR2GRAY) for idx in indices]
            allowed = tracking_guard(username, video_id, path, (frame, frame))
            return find_cars(image, backgrounds, device,
                             (lambda point: allowed(point, frame)) if allowed else None)

        # Detection shares the model and worker with full-video tracking.
        with lock:
            if any(j['status'] in ('queued','running') for j in jobs.values()):
                raise HTTPException(409, 'Finish the current tracking run first.')
            future = executor.submit(locate)
        try:
            return future.result()
        except (RuntimeError, ImportError, ValueError, OSError, cv2.error) as exc:
            raise HTTPException(422, 'RF-DETR could not scan this frame. Try a manual box.') from exc

    @app.put('/api/videos/{video_id}/calibration/finish')
    def overhead_finish(video_id: str, body: OverheadLine, username=Depends(user)):
        path = video(username, video_id)
        if len(body.finish) not in (0, 2) or any(abs(n) > 1e5 for p in body.finish for n in p):
            raise HTTPException(422, 'Select two endpoints on the track or clear the line.')
        folder = artifact(username, video_id, 'calibration.json').parent
        with lock:
            cal = calibration(username, video_id)
            if not cal:
                raise HTTPException(422, 'Calibrate the track first.')
            try:
                plane = FloorProjection(path, folder, cal, matrix_for(cal))
                if plane.plane_key != body.plane_key:
                    raise HTTPException(409, 'Calibration changed. Reopen the overhead view.')
                line = TimingLine(finish=plane.reference_pixels(body.finish), finish_reference=plane.reference)
                line.validate_line(video_metadata(path))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (cv2.error, np.linalg.LinAlgError):
                raise HTTPException(422, 'Could not map the line. Try the camera view.')
            cal.finish, cal.finish_reference = line.finish, line.finish_reference
            atomic_json(folder / 'calibration.json', cal.model_dump())
        return cal

    @app.get('/api/videos/{video_id}/overhead')
    @app.get('/api/videos/{video_id}/limits')
    def limits_preview(video_id: str, detect: bool = False, username=Depends(user)):
        cal = calibration(username, video_id)
        if not cal:
            raise HTTPException(422, 'Calibrate the track first.')
        try:
            with projection_lock:
                # Only the calibration image is needed to draw the track boundary.
                plane = TrackPlane(video(username, video_id), artifact(username, video_id, 'calibration.json').parent,
                                   cal, matrix_for(cal), frame_range=(cal.reference, cal.reference))
                suggestion = suggest_limits(plane) if detect else None
                boundary = list(cal.drive_mask.outer) if cal.drive_mask else []
                if suggestion:
                    boundary.extend(suggestion.outer)
                data = dict(cars=[])
                plane.render(data, video_id, boundary=boundary)
                return dict(data['bird'], maskOrigin=mask_origin(plane, data['bird']),
                            suggestedLimits=suggestion)
        except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
            raise HTTPException(422, 'Check the track calibration before opening the overhead view.') from exc

    def publish(job, username, video_id, path, result, options, offset, allowed, start_at=0):
        def progress(fraction, message):
            job.update(status='running', progress=offset+(1-offset)*fraction, message=message)
        review_gaps(path, result, job['_cancel'], progress, device=options.device, rf_detr=options.rf_detr,
                    bidirectional=options.bidirectional, allowed=allowed, start_at=start_at)
        with lock:
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled')
                return
            target = artifact(username, video_id, 'tracks.json')
            if target.exists():
                atomic_json(target.with_name('previous.json'), json.loads(target.read_text(encoding='utf-8')))
            atomic_json(target, result)
            job.update(status='done', progress=1, message='Tracking complete')

    def recover_only(job, username, video_id, options):
        try:
            path = video(username, video_id)
            result = json.loads(artifact(username, video_id, 'tracks.json').read_text(encoding='utf-8'))
            publish(job, username, video_id, path, result, options, 0,
                    tracking_guard(username, video_id, path, tracked_range(result)))
        except Exception as exc:
            job.update(status='error', message=str(exc))

    def run_job(job, username, video_id, request):
        try:
            path = video(username, video_id)
            meta = video_metadata(path)
            first_index, last = request.frame, request.end_frame
            count = last - first_index + 1
            job.update(status='running', message='Learning the background of the selected range', progress=0.01)
            indices = np.linspace(first_index, last, min(9, count), dtype=int)
            images = read_frames(path, indices, job['_cancel'])
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled'); return
            job['progress'] = .1
            background = median_background(images)
            first = images[0]
            del images
            allowed = tracking_guard(username, video_id, path, (first_index, last))
            boxes = [car.bbox for car in request.cars]
            if allowed and any(not allowed((x+w/2,y+h/2), request.frame) for x,y,w,h in boxes):
                raise ValueError('A selected car is outside the track limits. Edit the limits or the selection.')
            joint = TrafficTracker.try_create(first, boxes, background, meta['fps'],
                                              (lambda p: allowed(p, first_index)) if allowed else None,
                                              request.learn_appearance, frame_count=count)
            if joint is None and len(boxes) > 1:
                joint = JointTracker(first, boxes, background, meta['fps'])
            motion = None if joint else MotionLock.try_create(first, boxes[0], background, meta['fps'])
            tracker = None if joint else (motion or HybridSingleObjectTracker(first, boxes[0], background))
            result = dict(video=dict(id=video_id, **meta), start_frame=first_index, end_frame=last,
                          engine='traffic' if isinstance(joint, TrafficTracker) else
                                 'joint' if joint else 'motion-lock' if motion else 'hybrid',
                          limits_applied=allowed is not None, cars=[])
            def sample(row, index):
                return dict(frame=index, x=row.point[0], y=row.point[1], bbox=list(row.bbox), state=row.state, observed=row.observed)
            seeds = joint.initial_samples if joint else [tracker.initial_sample]
            for car, seed in zip(request.cars, seeds):
                result['cars'].append(dict(id=car.id, name=car.name, bbox=list(car.bbox), samples=[sample(seed, request.frame)]))
            if request.keep_prefix:
                old = json.loads(artifact(username, video_id,'tracks.json').read_text(encoding='utf-8'))
                if (len(old['cars']) != 1 or len(result['cars']) != 1 or
                        not old['start_frame'] < request.frame < tracked_range(old)[1] or
                        old['video']['id'] != video_id or old['video']['frames'] != meta['frames']):
                    raise ValueError('To resume tracking, select one car in the same video.')
                old_car = old['cars'][0]
                prefix = old_car['samples'][:request.frame-old['start_frame']]
                if not prefix or prefix[-1]['frame'] != request.frame-1:
                    raise ValueError('Tracking cannot resume because the saved track has a gap.')
                current = result['cars'][0]
                current['samples'][0]['state'] = 'corrected'
                current.update(id=old_car['id'],name=old_car['name'],bbox=old_car['bbox'],
                               samples=prefix+current['samples'])
                result['start_frame'] = old['start_frame']
                result['corrected_frame'] = request.frame
            offset = .66 if request.rf_detr else .85 if request.bidirectional else 1.
            # TrafficTracker keeps measurements, so the decoder can reuse its images.
            # Its foreground step needs no tracker state: prepare the next frame
            # in the decode threads while the tracker works.
            traffic = isinstance(joint, TrafficTracker)
            with tracking_frames(path, first_index+1, last, job['_cancel'], prefetch=traffic,
                                 prepare=joint.foreground.prepare if traffic else None) as frames:
                for index, image, *prepared in frames:
                    kwargs = {'allowed': lambda p, i=index: allowed(p, i)} if allowed else {}
                    if prepared:
                        kwargs['prepared'] = prepared[0]
                    elapsed = index-request.frame
                    rows = joint.update(image, elapsed, **kwargs) if joint else [tracker.update(image, elapsed, **kwargs)]
                    for i, earlier in getattr(joint, 'revisions', {}).items():
                        # A car identified on appearance: its body was already in
                        # view for a few frames. Fill those frames in.
                        samples = result['cars'][i]['samples']
                        base = len(samples) - elapsed      # samples[base+e] is elapsed frame e
                        for row in earlier:
                            if 0 < row.frame_idx < elapsed and not samples[base+row.frame_idx]['observed']:
                                samples[base+row.frame_idx] = sample(row, request.frame+row.frame_idx)
                    if getattr(joint, 'revisions', None):
                        joint.revisions.clear()
                    for i, (car, row) in enumerate(zip(result['cars'], rows)):
                        if motion and motion.confirmed is not None:
                            car['samples'][-1] = sample(motion.confirmed, index-1)
                        car['samples'].append(sample(row,index))
                        if joint and i in joint.reid_hits:
                            car['samples'][-1]['reidentified'] = True
                    job.update(progress=.1+(offset-.1)*elapsed/(count-1),
                               message=f'Tracking {elapsed+1} / {count} frames · F{index}')
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled')
                return
            if joint:
                result['association'] = dict(high=joint.high_matches, low=joint.low_matches)
                if joint.reid_stats:
                    result['association']['reid'] = joint.reid_stats
                if len(boxes) > 1:
                    status = joint.appearance_status if traffic else ('unavailable' if request.learn_appearance else 'off')
                    result['association']['appearance_status'] = status
                    if status == 'active':
                        result['association']['appearance_returns'] = joint.returns
                if isinstance(joint, TrafficTracker):
                    result['association']['merges'] = [joint.merges, joint.releases]
            publish(job, username, video_id, path, result, request, offset, allowed, request.frame)
        except Exception as exc:
            job.update(status='error', message=str(exc))

    @app.post('/api/videos/{video_id}/track')
    def track(video_id: str, body: TrackRequest, username=Depends(user)):
        meta = video_metadata(video(username, video_id))
        if body.frame >= meta['frames'] - 1:
            raise HTTPException(422, 'Choose an earlier frame and select the car again. Tracking needs at least two frames; the final frame cannot be a starting point.')
        last = meta['frames'] - 1
        if body.keep_prefix:
            saved = read_optional(artifact(username, video_id, 'tracks.json'))
            if not saved or len(body.cars) != 1 or len(saved['cars']) != 1:
                raise HTTPException(422, 'Save a track for a single car before resuming.')
            first, last = tracked_range(saved)
            if not first < body.frame < last or body.end_frame not in (None, last):
                raise HTTPException(422, 'Resume within the saved range or start a new analysis.')
        if body.end_frame is None:
            body.end_frame = last
        if not body.frame < body.end_frame < meta['frames']:
            raise HTTPException(422, 'End on a frame after the start and within the recording.')
        if len(set(c.id for c in body.cars)) != len(body.cars):
            raise HTTPException(422, 'Car IDs must be unique.')
        centers = []
        for car in body.cars:
            x,y,w,h = car.bbox
            if w < 4 or h < 4 or x < 0 or y < 0 or x+w > meta['width'] or y+h > meta['height']:
                raise HTTPException(422, 'Each selection box must fit inside the recording and be at least 4 pixels wide and high.')
            center = (x+w/2, y+h/2)
            if any(math.dist(center, point) < 1 for point in centers):
                raise HTTPException(422, 'Select each car only once. Choose a frame where the cars are separate.')
            centers.append(center)
        return enqueue(username, video_id, body)

    @app.post('/api/videos/{video_id}/recover')
    def detect_gaps(video_id: str, body: AnalysisOptions | None = None, username=Depends(user)):
        if not artifact(username, video_id, 'tracks.json').exists():
            raise HTTPException(404, 'Track the recording first.')
        options = body or AnalysisOptions()
        if not options.rf_detr and not options.bidirectional:
            raise HTTPException(422, 'Enable RF-DETR or bidirectional tracking first.')
        return enqueue(username, video_id, options)

    def enqueue(username, video_id, body):
        if body.rf_detr and not available():
            raise HTTPException(422, 'RF-DETR Small weights or dependencies are unavailable.')
        with lock:
            if any(j['status'] in ('queued','running') for j in jobs.values()):
                raise HTTPException(409, 'Another tracking job is running. Wait or cancel it first.')
            jobs.clear()
            jid = secrets.token_hex(12)
            job = dict(id=jid, video_id=video_id, status='queued', progress=0, message='Queued', _user=username, _cancel=threading.Event())
            jobs[jid] = job
            if not isinstance(body, TrackRequest):
                executor.submit(recover_only, job, username, video_id, body)
            else:
                executor.submit(run_job, job, username, video_id, body)
        return public_job(job)

    def find_job(jid, username):
        job = jobs.get(jid)
        if not job or job['_user'] != username:
            raise HTTPException(404, 'Job not found.')
        return job

    @app.get('/api/jobs')
    def active_jobs(username=Depends(user)):
        return [public_job(j) for j in jobs.values() if j['_user'] == username
                and j['status'] in ('queued', 'running')]

    @app.get('/api/jobs/{jid}')
    def job_status(jid: str, username=Depends(user)):
        return public_job(find_job(jid, username))

    @app.post('/api/jobs/{jid}/cancel')
    def cancel_job(jid: str, username=Depends(user)):
        with lock:
            job = find_job(jid, username)
            job['_cancel'].set()
        return public_job(job)

    def result_for(username, video_id):
        path = artifact(username, video_id, 'tracks.json')
        if not path.exists():
            raise HTTPException(404, 'No tracking results yet.')
        raw = json.loads(path.read_text(encoding='utf-8'))
        cal = calibration(username, video_id)
        if not cal:
            return analyse(raw, None, timing=timing_line(username, video_id))
        with projection_lock:
            try:
                plane = TrackPlane(video(username, video_id), path.parent, cal, matrix_for(cal),
                                   frame_range=tracked_range(raw))
                result = analyse(raw, cal, plane)
                plane.render(result, video_id, boundary=cal.drive_mask.outer if cal.drive_mask else [])
                result["bird"]["maskOrigin"] = mask_origin(plane, result["bird"])
                return result
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                result = analyse(raw, cal)
                result['bird_error'] = str(exc) if isinstance(exc, ValueError) else 'Could not generate the overhead view. Check the video and calibration.'
                return result

    @app.get('/api/videos/{video_id}/results')
    def results(video_id: str, username=Depends(user)):
        return JSONResponse(result_for(username, video_id))

    @app.patch('/api/videos/{video_id}/cars/{car_id}')
    def rename_car(video_id: str, car_id: int, body: CarName, username=Depends(user)):
        path = artifact(username, video_id, 'tracks.json')
        with lock:
            if any(j['_user'] == username and j['video_id'] == video_id and j['status'] in ('queued', 'running')
                   for j in jobs.values()):
                raise HTTPException(409, 'Wait for tracking to finish before renaming a car.')
            saved = read_optional(path)
            if not saved:
                raise HTTPException(404, 'Track the recording first.')
            car = next((c for c in saved['cars'] if c['id'] == car_id), None)
            if car is None:
                raise HTTPException(404, 'This car is no longer in the saved results.')
            car['name'] = body.name
            atomic_json(path, saved)
            return dict(id=car_id, name=body.name)

    @app.get('/api/videos/{video_id}/export/{format}')
    def export(video_id: str, format: str, username=Depends(user)):
        result = result_for(username, video_id)
        if format == 'json':
            return Response(json.dumps(result, allow_nan=False), media_type='application/json', headers={'Content-Disposition':'attachment; filename="session.json"'})
        if format != 'csv':
            raise HTTPException(404, 'Unknown format.')
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer)
        writer.writerow(['car_id','frame','time_s','x_px','y_px','state','observed','x_m','y_m','speed_kmh',
                         'rf_x_px','rf_y_px','rf_score','rf_x_m','rf_y_m','accel_m_s2','phase',
                         'g_long','g_lat','g_total','turn_rate_dps','lap_number','lap_time_s','lap_has_gaps','lap_estimated',
                         'car_name','reidentified'])
        for car in result['cars']:
            name = car.get('name', '')
            # Keep the display name as text in spreadsheet applications.
            if name.lstrip().startswith(('=', '+', '-', '@')):
                name = "'" + name
            # Each crossing starts the next lap. Partial laps are left blank.
            remaining = iter(car['laps'])
            lap = next(remaining, None)
            for row in car['samples']:
                while lap and row['frame'] >= lap['end_frame']:
                    lap = next(remaining, None)
                timing = (lap['lap_number'], lap['lap_time'], int(lap['has_gaps']), int(lap['estimated'])) if (
                    lap and row['frame'] >= lap['start_frame']) else ('', '', '', '')
                hit = row.get('recovery', {})
                xy = ['', ''] if row.get('state') == 'lost' else [row['x'], row['y']]
                writer.writerow([car['id'], row['frame'], row['frame']/result['video']['fps'], *xy,row['state'],int(row['observed']),*(row['world'] or ['', '']),row['speed'],
                                 hit.get('x'),hit.get('y'),hit.get('score'),*(hit.get('world') or ['', '']),
                                 row['accel'],row['phase'],row['g_long'],row['g_lat'],row['g_total'],row['turn_rate_dps'],
                                 *timing,name,int(row.get('reidentified', False))])
        return Response(buffer.getvalue(), media_type='text/csv', headers={'Content-Disposition':'attachment; filename="trajectory.csv"'})

    dist = Path(frontend_dir or ROOT / 'frontend/dist')
    if serve_frontend and dist.exists():
        app.mount('/assets', StaticFiles(directory=dist/'assets'), name='assets')
        @app.get('/calibration-board.svg')
        def board():
            return FileResponse(dist/'calibration-board.svg', media_type='image/svg+xml')
        @app.get('/')
        def index():
            return FileResponse(dist/'index.html')
    return app
