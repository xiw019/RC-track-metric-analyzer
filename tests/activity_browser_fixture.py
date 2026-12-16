"""Exercise activity management using a temporary, calibrated oval."""

from hashlib import sha256
import json
from pathlib import Path

from browser_fixture import main


def check_activities():
    originals: dict[Path, bytes] = {}

    def prepare(root: Path):
        library = root / 'users' / 'local'
        studio, = (library / 'studio').iterdir()
        calibration = studio / 'calibration.json'
        data = json.loads(calibration.read_bytes())
        # Older outlines predate the automatic check flag.
        data.pop('limits_checked')
        # Manual calibration centers the rectangle at (10, 15) metres.
        data['drive_mask'] = dict(outer=[[7, 13.4], [13, 13.4], [13, 16.6], [7, 16.6]], holes=[])
        calibration.write_text(json.dumps(data), encoding='utf-8')
        for path in (library / 'videos' / 'Oval.avi', studio / 'tracks.json', calibration):
            originals[path] = sha256(path.read_bytes()).digest()

    def verify(root: Path):
        for path, digest in originals.items():
            if sha256(path.read_bytes()).digest() != digest:
                raise AssertionError(f'Activity edited the original {path.relative_to(root)}')

    main(runner='frontend/tests/runActivities.mjs', setup=prepare, verify=verify)


if __name__ == '__main__':
    check_activities()
