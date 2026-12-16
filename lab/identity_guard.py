"""Online identity guard: learn each car while it drives, and undo identity swaps.

It sits on top of any multi-car tracker and only relabels its outputs. Twice a
second it scores the recent views of every track against a classifier trained
on this race so far:

  learn   the first WARM_S seconds are trusted. Later views wait HOLD_S and are
          learned only if the classifier already agrees with their identity.
  correct a one-to-one reassignment must beat the current one by `margin`
          (decayed mean log likelihood) on two consecutive ticks.

A swap inside the warm-up is learned as truth and cannot be undone.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

TICK_S, WARM_S, HOLD_S, REFIT_S = .5, 10., 2., 5.
DECAY, FLOOR = .6, -5.


class IdentityGuard:
    def __init__(self, n: int, margin: float = 3.):
        self.n, self.margin = n, margin
        self.owner = np.arange(n)          # owner[track] = car identity
        self.model, self.next_fit = None, WARM_S
        self.X, self.y, self.pending = [], [], []
        self.evidence, self.streak = np.zeros((n, n)), None
        self.events = []                   # (time, new owner)
        self.rejected = 0

    def _fit(self):
        X, y = np.concatenate(self.X), np.concatenate(self.y)
        if len(np.unique(y)) == self.n:
            self.model = LogisticRegression(max_iter=1000, C=1.).fit(X, y)

    def tick(self, t: float, views: dict[int, np.ndarray]):
        """views: track index -> feature rows seen since the last tick. Returns owner."""
        if t <= WARM_S:
            for k, x in views.items():
                self.X.append(x), self.y.append(np.full(len(x), self.owner[k]))
            return self.owner
        if t >= self.next_fit:
            self._fit()
            self.next_fit = t + REFIT_S
        if self.model is None:
            return self.owner
        self.evidence *= DECAY
        for k, x in views.items():
            p = np.log(np.maximum(self.model.predict_proba(x), 1e-9)).clip(FLOOR).mean(0)
            self.evidence[k] += p
            self.pending.append((t, k, x, int(p.argmax())))
        rows, cols = linear_sum_assignment(-self.evidence)
        gain = self.evidence[rows, cols].sum() - self.evidence[rows, self.owner].sum()
        proposal = tuple(cols) if gain > self.margin and tuple(cols) != tuple(self.owner) else None
        if proposal is not None and proposal == self.streak:
            changed = {k for k in range(self.n) if cols[k] != self.owner[k]}
            self.owner = np.array(cols)
            self.pending = [p for p in self.pending if p[1] not in changed]
            self.events.append((t, proposal))
            self.streak = None
        else:
            self.streak = proposal
        wait = []
        for item in self.pending:
            t0, k, x, best = item
            if t - t0 < HOLD_S or self.streak is not None:
                wait.append(item)
            elif best == self.owner[k]:
                self.X.append(x), self.y.append(np.full(len(x), best))
            else:
                self.rejected += 1
        self.pending = wait
        return self.owner


def replay(X, track, t, n, margin, end=None):
    """Run the guard causally over stored views. Returns guard and [(time, owner)]."""
    g, history = IdentityGuard(n, margin), []
    order = np.argsort(t, kind="stable")
    X, track, t = X[order], track[order], t[order]
    for tick in np.arange(TICK_S, (end or t.max()) + TICK_S, TICK_S):
        a, b = np.searchsorted(t, [tick - TICK_S, tick])
        views = {int(k): X[a:b][track[a:b] == k] for k in np.unique(track[a:b])}
        history.append((tick, g.tick(tick, views).copy()))
    return g, history
