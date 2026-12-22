"""Exercise activity management using a temporary, calibrated oval."""

from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from browser_fixture import main
from src.live.devices import CameraDevice
from src.live.receiver import WindowsReceiver
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.practice_store import PracticeStore


def check_activities():
    originals: dict[Path, bytes] = {}
    source = ['-re', '-stream_loop', '-1', '-i']

    def prepare(root: Path):
        library = root / 'users' / 'local'
        source.append(str(library / 'videos' / 'Oval.avi'))
        studio, = (library / 'studio').iterdir()
        calibration = studio / 'calibration.json'
        data = json.loads(calibration.read_bytes())
        # Older outlines predate the automatic check flag.
        data.pop('limits_checked')
        # A clipped corner distinguishes the two ends of the oval.
        data['drive_mask'] = dict(outer=[[7, 13.4], [13, 13.4], [13, 16.6],
                                         [7.4, 16.6], [7, 16.3]], holes=[])
        calibration.write_text(json.dumps(data), encoding='utf-8')
        for path in (library / 'videos' / 'Oval.avi', studio / 'tracks.json', calibration):
            originals[path] = sha256(path.read_bytes()).digest()

    def verify(root: Path):
        for path, digest in originals.items():
            if sha256(path.read_bytes()).digest() != digest:
                raise AssertionError(f'Activity edited the original {path.relative_to(root)}')

    end_run = PracticeStore.end_run

    def close_run(store, reason):
        if store.run and store.run.name == 'Interrupted close' and reason == 'stopped':
            raise CatalogueUnavailable('Simulated final write failure.')
        return end_run(store, reason)

    # Use real FFmpeg, Run import and catalogue reads even for the simulated failed close.
    inputs = [CameraDevice('Desk camera', '@desk'), CameraDevice('Track camera', '@track')]
    with patch('src.web.routes.live.cameras', return_value=inputs), \
            patch.object(PracticeStore, 'end_run', close_run), \
            patch.object(WindowsReceiver, 'source', return_value=source):
        main(runner='frontend/tests/runActivities.mjs', setup=prepare, verify=verify)


if __name__ == '__main__':
    check_activities()
