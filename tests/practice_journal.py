"""Inspect persisted admission evidence without exposing track IDs to the UI."""

import json

from src.web.routes.vehicles import Assignment, AssignmentBatch
from src.web.services.practice_identity import history


def read_history(store):
    with store.catalogue.transaction() as db:
        rows = history(db, store.session)
        if not rows:
            return []
        tracks = {row['id']: [] for row in rows}
        for stint, key, started, method in db.execute("""
                SELECT stint, id, started, method FROM practice_tracks
                WHERE stint IN (SELECT value FROM json_each(?)) ORDER BY stint, started""",
                (json.dumps(list(tracks)),)):
            tracks[stint].append(dict(id=key, started=started, method=method))
        return [dict(row, tracks=tracks[row['id']]) for row in rows]


def assign_stint(library, car, vehicle, revision=0, **options):
    change = Assignment(car=car, vehicle=vehicle, revision=revision, **options)
    return library.assign('live', AssignmentBatch(changes=[change]))
