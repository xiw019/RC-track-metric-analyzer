"""Owner-wide limits on saved practice photos, independent of Run visibility."""

import json

from .activity_catalogue import Conflict


def _settings(db):
    if db is None:
        return None, 0
    return db.execute('SELECT photo_limit, revision FROM practice_photo_archive WHERE id=1').fetchone() or (None, 0)


def _count(db):
    # SQLite can count the compact primary-key index without reading the JPEGs.
    return db.execute('SELECT count(*) FROM practice_photos').fetchone()[0] if db is not None else 0


def read(catalogue):
    with catalogue.transaction() as db:
        limit, revision = _settings(db)
        return dict(count=_count(db), limit=limit, revision=revision)


def save(catalogue, limit, revision):
    with catalogue.transaction(write=True) as db:
        if revision != _settings(db)[1]:
            raise Conflict('Refresh the photo archive and try again.')
        db.execute('INSERT OR REPLACE INTO practice_photo_archive VALUES(1,?,?)', (limit, revision + 1))
        return dict(count=_count(db), limit=limit, revision=revision + 1)


def rejected(db, keys):
    """Reserve remaining slots in capture order under the batch's write lock."""
    limit, _ = _settings(db)
    if limit is None:
        return set()
    free = max(0, limit - _count(db)) if limit else 0
    if len(keys) <= free:
        return set()
    # A better shot of an existing Stint needs no new slot, even over the limit.
    existing = {key for key, in db.execute(
        'SELECT stint FROM practice_photos WHERE stint IN (SELECT value FROM json_each(?))', (json.dumps(keys),))}
    new = [key for key in keys if key not in existing]
    return set(new[free:])
