"""Read only QuickTime camera keys. Ignore GPS, audio and unrelated metadata."""
from pathlib import Path
import struct


def _atoms(data, start, end):
    while start + 8 <= end:
        size, kind = struct.unpack_from('>I4s', data, start)
        header = 8
        if size == 1 and start + 16 <= end:
            size = struct.unpack_from('>Q', data, start + 8)[0]
            header = 16
        if size < header or start + size > end:
            return
        yield kind, start + header, start + size
        start += size


def _metadata(data, start, end):
    # In QuickTime 'meta' may have a four-byte version/flags prefix.
    if data[start:start+4] == bytes(4):
        start += 4
    parts = {kind: (a, b) for kind, a, b in _atoms(data, start, end)}
    if b'keys' not in parts or b'ilst' not in parts:
        return {}
    a, b = parts[b'keys']
    labels = [data[x:y] for _, x, y in _atoms(data, a+8, b)]
    fields = {}
    for key, first, last in _atoms(data, *parts[b'ilst']):
        index = int.from_bytes(key, 'big') - 1
        if index < 0 or index >= len(labels):
            continue
        for kind, p, q in _atoms(data, first, last):
            if kind != b'data' or q-p < 9 or q-p > 200:
                continue
            if labels[index] == b'com.apple.quicktime.camera.lens_model':
                fields['lens'] = data[p+8:q].decode('utf-8', 'replace')
            elif labels[index] == b'com.apple.quicktime.camera.focal_length.35mm_equivalent':
                mm = int.from_bytes(data[p+8:q], 'big')
                if 0 < mm < 1000:
                    fields['equivalent_mm'] = mm
    return fields


def camera_info(path: Path):
    if path.suffix.lower() not in {'.mov', '.mp4'}:
        return None
    # Skip large mdat payloads and never map the recording into memory.
    size = path.stat().st_size
    with path.open('rb') as f:
        while f.tell() + 8 <= size:
            pos = f.tell()
            length, kind = struct.unpack('>I4s', f.read(8))
            if length == 1 and pos + 16 <= size:
                length = int.from_bytes(f.read(8), 'big')
            if length < f.tell()-pos or pos+length > size:
                break
            if kind == b'moov' and length < 32*1024**2:
                data = f.read(pos+length-f.tell())
                for box, a, b in _atoms(data, 0, len(data)):
                    if box != b'trak':
                        continue
                    for atom, start, end in _atoms(data, a, b):
                        if atom == b'meta':
                            fields = _metadata(data, start, end)
                            if fields.get('lens'):
                                return fields
            f.seek(pos+length)
    return None
