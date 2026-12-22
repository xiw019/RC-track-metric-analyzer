"""Fit an owner-local classifier from explicit labels, never from predictions."""
from collections import defaultdict
from itertools import combinations
import sqlite3
from time import monotonic

import cv2
import numpy as np

from ...core.reid import PHOTO_DESCRIPTOR_VERSION, IdentityGallery, describe_photo
from .practice_identity import VISIBLE_STINTS, photo_camera
from .vehicle_shells import current_filter

MAX_VIEWS = 8
MAX_CARS = 32
PAIR_QUERY_SECONDS = 0.5


def feature(jpeg):
    if not jpeg:
        return None
    try:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return describe_photo(image)


def _co_visible(db, keys):
    """Check only overlapping local labels. Both lookups use positions(stint, at)."""
    if len(keys) < 2:
        return []
    slots = ','.join('?' for _ in keys)
    sql = f"""
        WITH selected AS (
            SELECT id, run, vehicle, started, seen FROM stints WHERE id IN ({slots})
        )
        SELECT a.id, b.id FROM selected a JOIN selected b
          ON a.run=b.run AND a.vehicle!=b.vehicle AND a.id<b.id
         AND a.started<=b.seen AND b.started<=a.seen
        WHERE EXISTS (
            SELECT 1 FROM positions p JOIN positions q ON q.stint=b.id AND q.at=p.at
            WHERE p.stint=a.id AND p.at BETWEEN max(a.started,b.started) AND min(a.seen,b.seen)
        )"""
    # Bound this optional read so a long search cannot hold up the practice writer.
    deadline = monotonic() + PAIR_QUERY_SECONDS
    expired = False

    def over_budget():
        nonlocal expired
        expired = monotonic() >= deadline
        return expired

    db.set_progress_handler(over_budget, 1000)
    try:
        return [(a, b) for a, b in db.execute(sql, tuple(keys))]
    except sqlite3.OperationalError as exc:
        if expired and getattr(exc, 'sqlite_errorcode', None) == sqlite3.SQLITE_INTERRUPT:
            return None
        raise
    finally:
        db.set_progress_handler(None, 0)


def sample_pairs(entries, decoded, co_visible):
    """Canonical Stint IDs keep pairs reusable without exposing them in the API."""
    local = defaultdict(list)
    for row in entries:
        if row['id'] in decoded:
            local[row['vehicle_id']].append(row['id'])
    return {
        'same_car': [pair for ids in local.values() for pair in combinations(sorted(ids), 2)],
        'co_visible': [(a, b) for a, b in co_visible if a in decoded and b in decoded],
    }


def _photo_flags(db, session, tables, entries):
    """Include previous shells and deleted crops without fetching image bytes."""
    for table, flag in (('practice_photos', 'has_photo'), ('practice_deleted_photos', 'photo_deleted')):
        if table not in tables:
            continue
        for key, in db.execute(f"""
            SELECT s.id FROM practice_runs r JOIN stints s ON s.run=r.id
            JOIN {table} p ON p.stint=s.id WHERE r.session=?""", (session,)):
            if key in entries:
                entries[key][flag] = True
    if 'practice_photo_sources' not in tables:
        return
    for key, at, track, camera, version in db.execute("""
            SELECT p.stint, p.at, p.track, p.camera, p.descriptor_version
            FROM practice_runs r JOIN stints s ON s.run=r.id
            JOIN practice_photo_sources p ON p.stint=s.id WHERE r.session=?""", (session,)):
        row = entries.get(key)
        if row is None or not row.get('has_photo'):
            continue
        source = dict(at=at, track=track, descriptor_version=version)
        if photo_camera(camera):
            source['camera'] = camera
        row['photo_source'] = source


def _label_source(db):
    # Early catalogues gave feedback an independent rowid. Even an accidental
    # match after migration lacks the review snapshot of an audited change.
    if not any(col[1] == 'before_review' for col in db.execute('PRAGMA table_info(assignments)')):
        return 'NULL'
    return """(SELECT CASE WHEN origin.previous=origin.vehicle THEN 'confirmation' ELSE 'assignment' END
               FROM assignments origin WHERE origin.rowid=f.rowid AND origin.stint=s.id
               AND origin.vehicle=s.vehicle AND origin.before_review IS NOT NULL)"""


def collect(db, session, data):
    """Take one consistent snapshot. Do all image decoding and fitting after commit."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not data['entries']:
        return [], {}, []
    entries = {r['id']: r for r in data['entries']}
    _photo_flags(db, session, tables, entries)
    pending = set()
    for key, row in entries.items():
        if row.get('has_photo') and row['reason'] and not row.get('previous_shell'):
            row['can_learn'] = True
            pending.add(key)
    if 'practice_feedback' not in tables or 'practice_photos' not in tables:
        return [], {}, []
    # Filter remote labels before they take a training slot or load a JPEG.
    shared = {c['id'] for c in data['identities'] if c['cross_session']}
    labels = {}
    counts = defaultdict(int)
    for key, car, source in db.execute(f"""
        SELECT s.id, e.vehicle_id, CASE WHEN r.session=? THEN {_label_source(db)} END
        FROM {VISIBLE_STINTS}
        JOIN practice_feedback f ON f.stint=s.id JOIN practice_photos p ON p.stint=s.id
        JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
        WHERE s.reason IS NOT NULL {current_filter(db)}
        ORDER BY f.rowid DESC""", (session,)):
        if key in pending:
            entries[key]['confirmed'] = True
            if source:
                entries[key]['label_source'] = source
            pending.remove(key)
        elif car not in shared:
            continue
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
    samples = [(key, car, photos.pop(key)) for key, car in labels.items()]
    # The classifier can use named cars from other Sessions. Pair evidence cannot.
    local = labels.keys() & entries.keys()
    co_visible = _co_visible(db, local) if 'positions' in tables else []
    return samples, photos, co_visible


def recommend(data, samples, photos, co_visible, *, shells):
    groups = defaultdict(list)
    decoded = set()
    for key, car, jpeg in samples:
        vector = feature(jpeg)
        if vector is not None:
            groups[car].append(vector)
            decoded.add(key)
    for row in data['entries']:
        if row['id'] in decoded:
            row['in_training'] = True
            row['training_descriptor'] = PHOTO_DESCRIPTOR_VERSION
    if co_visible is None:
        data['pairs'] = None
    elif any(row.get('can_learn') for row in data['entries']):
        pairs = sample_pairs(data['entries'], decoded, co_visible)
        data['pairs'] = {kind: len(items) for kind, items in pairs.items()}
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
        if car == row['vehicle_id'] or not shells.current(row['id'], car):
            continue
        if any(
                other['started'] <= row['seen'] and other['seen'] >= row['started']
                for other in occupied[row['run'], car]):
            continue
        row['suggestion'] = car
    return data
