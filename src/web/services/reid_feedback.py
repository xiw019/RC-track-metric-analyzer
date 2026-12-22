"""Fit an owner-local classifier from explicit labels, never from predictions."""
from collections import defaultdict

import cv2
import numpy as np

from ...core.reid import IdentityGallery, describe_photo
from .practice_identity import VISIBLE_STINTS

MAX_VIEWS = 8
MAX_CARS = 32


def feature(jpeg):
    if not jpeg:
        return None
    try:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return describe_photo(image)


def collect(db, session, data):
    """Take one consistent snapshot. Do all image decoding and fitting after commit."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'practice_photos' not in tables or not data['entries']:
        return [], {}
    entries = {r['id']: r for r in data['entries'] if r['reason']}
    pending = set()
    for key, in db.execute("""
        SELECT s.id FROM practice_runs r JOIN stints s ON s.run=r.id
        JOIN practice_photos p ON p.stint=s.id WHERE r.session=?""", (session,)):
        if key in entries:
            entries[key]['can_learn'] = True
            pending.add(key)
    if 'practice_feedback' not in tables:
        return [], {}
    # Only named identities are shared across Sessions. Exclude removed Runs.
    allowed = {c['id'] for c in data['identities']}
    labels = {}
    counts = defaultdict(int)
    for key, car in db.execute(f"""
        SELECT s.id, e.vehicle_id FROM {VISIBLE_STINTS}
        JOIN practice_feedback f ON f.stint=s.id JOIN practice_photos p ON p.stint=s.id
        JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
        WHERE s.reason IS NOT NULL
        ORDER BY f.rowid DESC"""):
        if car not in allowed:
            continue
        if key in entries:
            entries[key]['confirmed'] = True
            pending.discard(key)
        if car not in counts and len(counts) >= MAX_CARS:
            continue
        if counts[car] < MAX_VIEWS:
            labels[key] = car
            counts[car] += 1
    # Do not decode the entire archive as the library grows. With one label
    # there is no competing car, so no unlabelled photo needs to be loaded.
    keys = list(labels)
    if len(counts) >= 2:
        keys.extend(pending)
    photos = {}
    for pos in range(0, len(keys), 500):
        batch = keys[pos:pos+500]
        slots = ','.join('?' for _ in batch)
        photos.update(db.execute(f'SELECT stint, jpeg FROM practice_photos WHERE stint IN ({slots})', batch))
    samples = [(car, photos.pop(key)) for key, car in labels.items()]
    return samples, photos


def recommend(data, samples, photos):
    groups = defaultdict(list)
    for car, jpeg in samples:
        vector = feature(jpeg)
        if vector is not None:
            groups[car].append(vector)
    for identity in data['identities']:
        identity['examples'] = len(groups.get(identity['id'], ()))
    if len(groups) < 2 or not photos:
        return data
    cars = list(groups)
    model = IdentityGallery.from_labels(list(groups.values()))
    occupied = defaultdict(list)
    for row in data['entries']:
        occupied[row['run'], row['vehicle_id']].append(row)
    for row in data['entries']:
        vector = feature(photos.get(row['id']))
        if vector is None:
            continue
        match = model.compare(vector)
        best = int(match.margin.argmax())
        if not match.distinct(best) or best != int(match.similarity.argmax()):
            continue
        car = cars[best]
        if car == row['vehicle_id'] or any(
                other['started'] <= row['seen'] and other['seen'] >= row['started']
                for other in occupied[row['run'], car]):
            continue
        row['suggestion'] = car
    return data
