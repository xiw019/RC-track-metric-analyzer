"""Propose a pose, then validate the source and catalogue again on explicit review."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
import secrets

from fastapi import HTTPException

from ...core.track_features import VERSION, rank
from ...domain.registration import Registration
from .activity_catalogue import ActivityCatalogue
from .track_library import TrackLibrary
from .track_observation import recording_floor


def changed():
    return HTTPException(409, 'The camera or map changed. Check the match again.')


def _stamp(db, session, source, live_scope):
    if not db:
        return (0, 0, 0, 0, 0)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def last(table, where='', args=()):
        if table not in tables:
            return 0
        return db.execute('SELECT COALESCE(MAX(rowid),0) FROM ' + table + where, args).fetchone()[0]

    return (last('revisions'), last('floor_references', ' WHERE id=?', (session,)),
            last('registrations', ' WHERE video=?', (source,)),
            last('match_decisions', ' WHERE session=? AND source=?', (session, source)),
            last('floor_references', ' WHERE id=?', (live_scope,)))


def _inverse(fit, points):
    c, s = math.cos(fit.angle_rad), math.sin(fit.angle_rad)
    u, v = fit.translation_m
    return [[c*(x-u)+s*(y-v), c*(y-v)-s*(x-u)] for x, y in points]


class TrackRecognition:
    def __init__(self, store, owner, session, source, *, live_scope=None):
        self.live_scope = live_scope
        self.library = TrackLibrary(store)
        self.owner, self.session, self.source = owner, session, source
        self.catalogue = ActivityCatalogue(store.data_root / 'users' / owner)
        self.asset = None
        self.bird = None
        self.references = {}
        self.saved = None
        self.outdated = False
        self.reference_key = None

    def _recording(self):
        activity, _ = self.catalogue.get(self.session)
        if not any(s.id == self.source for run in activity.runs for s in run.sources):
            raise HTTPException(404, 'Recording not found.')
        return self.library.snapshot(self.owner, self.source)

    def recording(self):
        with self.library.store.lock:
            self.asset = self._recording()
        self.bird, query = recording_floor(self.library.store, self.owner, self.asset)
        with self.library.store.lock:
            self._validate()
        return self.search(query, (self.asset.source_key, self.bird['planeKey']))

    def _validate(self):
        if self._recording().source_key != self.asset.source_key:
            raise changed()

    def _reference_valid(self, ref):
        if not ref.get('source_key'):
            return True
        activity, _ = self.catalogue.get(self.session)
        if not any(s.id == ref['source'] for run in activity.runs for s in run.sources):
            return False
        try:
            source = self.library.snapshot(self.owner, ref['source'])
            return source.source_key == ref['source_key']
        except HTTPException:
            return False

    def _references(self):
        with self.library._open(self.owner) as db:
            self.stamp = _stamp(db, self.session, self.source, self.live_scope)
            if not db:
                return
            if self.stamp[3]:
                self.saved = json.loads(db.execute('SELECT body FROM match_decisions WHERE rowid=?',
                                                   (self.stamp[3],)).fetchone()[0])
            has_floors = db.execute("SELECT 1 FROM sqlite_master WHERE name='floor_references'").fetchone()
            if self.stamp[4] or self.stamp[1]:
                key = self.live_scope if self.stamp[4] else self.session
                row = db.execute('SELECT body FROM floor_references WHERE id=?', (key,)).fetchone()
                ref = json.loads(row[0])
                self.outdated = not self._reference_valid(ref)
                if not self.outdated and ref.get('source') != self.source:
                    self.references[self.session] = ref
                    self.reference_key = ref.get('source_key') or ref['source']
            for track in self.library._tracks(db):
                for layout in track.layouts:
                    for revision in layout.revisions:
                        row = has_floors and db.execute('SELECT body FROM floor_references WHERE id=?',
                                                        (revision.id,)).fetchone()
                        ref = json.loads(row[0]) if row else {}
                        if self.stamp[4]:
                            # Other layouts can help identify the floor but cannot replace a newer gate.
                            ref.pop('finish', None)
                        label = f'{track.name} / {layout.name} / v{revision.number}'
                        self.references[revision.id] = dict(ref, outer=revision.outer, holes=revision.holes,
                                                            label=label)

    def search(self, query, identity):
        self.query = query
        self.identity = identity
        self._references()
        self.status, self.ranked = rank(query, self.references)
        self.token = sha256(repr((VERSION, self.session, self.source, identity, self.stamp,
                                  self.reference_key, self.outdated, self.ranked[:3])).encode()).hexdigest()
        previous = self.saved
        if previous and (previous['identity'] != list(identity) or previous['version'] != VERSION
                         or not self.ranked or previous['target'] != self.ranked[0][0]
                         or previous.get('reference_key') != self.reference_key):
            previous = None
        return dict(status=self.status, token=self.token, bird=self.bird, outdated=self.outdated,
                    outer=query['outer'], holes=query['holes'], has_reference=bool(self.stamp[1]) and not self.outdated,
                    saved=previous and previous['accepted'], total=len(self.references),
                    candidates=[self._candidate(*item) for item in self.ranked[:3]])

    def _candidate(self, key, match):
        target = self.references[key]
        fit = match.pose.alignment
        rings = [target.get('outer', ()), *target.get('holes', ())]
        return dict(id=key, label=target.get('label'), method=match.pose.method,
                    support=match.support, conflicts=match.conflicts, unmatched=match.unmatched,
                    rings=[_inverse(fit, ring) for ring in rings if ring],
                    finish=_inverse(fit, target.get('finish', [])),
                    pairs=[dict(local=p.local, mapped=q) for p, q in zip(
                        match.pose.anchors + match.pose.checks,
                        _inverse(fit, [p.target for p in match.pose.anchors + match.pose.checks]))],
                    residual_mm=round(max(fit.check_errors_m)*1000, 1),
                    scale_delta=round(100*(fit.scale_ratio-1), 2))

    def remember(self, query, *, token=None):
        if not query.get('features') and not query['outer']:
            raise HTTPException(422, 'No distinctive track features found.')
        with self.library._open(self.owner, write=True) as db:
            if token is not None:
                self._check(db, token)
                if self.outdated:
                    db.execute('DELETE FROM floor_references WHERE id=?', (self.session,))
            snapshot = dict(query, source=self.source,
                            source_key=self.asset.source_key if self.asset else None)
            db.execute('INSERT OR IGNORE INTO floor_references VALUES (?, ?)',
                       (self.session, json.dumps(snapshot)))
            if token is not None and not db.execute('SELECT changes()').fetchone()[0]:
                raise changed()

    def _check(self, db, token):
        if token != self.token or self.stamp != _stamp(db, self.session, self.source, self.live_scope):
            raise changed()

    def decide(self, token, accepted):
        if token != self.token or not self.ranked or (accepted and self.status != 'review'):
            raise changed()
        key, match = self.ranked[0]
        pose = match.pose
        record = dict(version=VERSION, target=key, accepted=accepted, identity=self.identity,
                      reference_key=self.reference_key,
                      pose=asdict(pose), support=match.support, conflicts=match.conflicts)
        if key == self.session and not self._reference_valid(self.references[key]):
            raise changed()
        with self.library._open(self.owner, write=True) as db:
            self._check(db, token)
            entry = secrets.token_hex(12)
            db.execute('INSERT INTO match_decisions (id,session,source,body) VALUES (?,?,?,?)',
                       (entry, self.session, self.source, json.dumps(record)))
            if accepted and self.asset and key != self.session:
                reg = Registration(entry, self.session, key, self.source, self.asset.asset_id,
                                   self.asset.interval, self.asset.source_key, self.bird['planeKey'],
                                   self.bird['reference'], pose.anchors, pose.checks, pose.alignment,
                                   'reviewed_' + pose.method)
                db.execute('INSERT INTO registrations (id,revision,video,body) VALUES (?,?,?,?)',
                           (entry, key, self.source, json.dumps(asdict(reg))))
        return dict(id=entry, target=key, angle=pose.alignment.angle_rad,
                    translation=pose.alignment.translation_m)

    def review_recording(self, token, action):
        self.recording()
        with self.library.store.lock:
            self._validate()
            if action == 'remember':
                self.remember(self.query, token=token)
            else:
                self.decide(token, action == 'confirm')
        return dict(action=action)
