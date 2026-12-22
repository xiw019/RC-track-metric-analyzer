"""Owner-wide limits on saved practice photos, independent of Run visibility."""

from .activity_catalogue import Conflict, has_table


def _settings(db):
    if not has_table(db, 'practice_photo_archive'):
        return None, 0
    return db.execute('SELECT photo_limit, revision FROM practice_photo_archive WHERE id=1').fetchone()


def _count(db):
    # SQLite can count the compact primary-key index without reading the JPEGs.
    return db.execute('SELECT count(*) FROM practice_photos').fetchone()[0] if has_table(db, 'practice_photos') else 0


def read(catalogue):
    with catalogue.transaction() as db:
        limit, revision = _settings(db)
        return dict(count=_count(db), limit=limit, revision=revision)


def save(catalogue, limit, revision):
    with catalogue.transaction(write=True) as db:
        if revision != _settings(db)[1]:
            raise Conflict('Refresh the photo archive and try again.')
        db.execute("""CREATE TABLE IF NOT EXISTS practice_photo_archive (
            id INTEGER PRIMARY KEY CHECK(id=1), photo_limit INTEGER, revision INTEGER NOT NULL)""")
        db.execute('INSERT OR REPLACE INTO practice_photo_archive VALUES(1,?,?)', (limit, revision + 1))
        return dict(count=_count(db), limit=limit, revision=revision + 1)


def rejected(db, photos):
    """Reserve remaining slots in capture order under the batch's write lock."""
    limit, _ = _settings(db)
    if limit is None:
        return set()
    free = max(0, limit - _count(db)) if limit else 0
    if len(photos) <= free:
        return set()
    # A better shot of an existing Stint needs no new slot, even over the limit.
    keys = list(dict.fromkeys(key for key, _ in photos))
    existing = set()
    for offset in range(0, len(keys), 500):
        batch = keys[offset:offset + 500]
        slots = ','.join('?' for _ in batch)
        existing.update(key for key, in db.execute(
            f'SELECT stint FROM practice_photos WHERE stint IN ({slots})', batch))
    new = [key for key in keys if key not in existing]
    return set(new[free:])
