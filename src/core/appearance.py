"""Learn what each car in one recording looks like, without labels.

While tracking runs, foreground bodies are joined into short, unambiguous
tracklets. Two views from one tracklet show the same car. Two tracklets in
the same frame show different cars. A small numpy network learns from these
constraints to map the handcrafted ``describe`` vector to an embedding in
which the cars of this recording separate.

Nothing is stored outside the run. The model is a few hundred kilobytes and
trains in one to three seconds on the CPU. A self-check refuses a model that
does not separate its own constraints.
"""
from __future__ import annotations

import math
import numpy as np

from .reid import describe

# Fit once after this much video, and again with more data later.
FIT_SECONDS = (5., 40.)
MIN_TRACKLETS = 8
MIN_PAIRS = 20
# Bound retained crops and the square matrix of simultaneous tracklets when
# a busy background produces many short chains.
MAX_TRACKLETS = 256


def _overlap(spans):
    """Pairs of distinct tracklets visible together, including shared endpoints."""
    start, end = np.asarray(spans).T
    visible = start[:, None] <= end[None, :]
    pairs = visible & visible.T
    np.fill_diagonal(pairs, False)
    return pairs


class AppearanceHead:
    """Two-layer network from a describe() vector to a unit embedding."""

    def __init__(self, dim, hidden=128, out=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, math.sqrt(2/dim), (dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = rng.normal(0, math.sqrt(1/hidden), (hidden, out)).astype(np.float32)
        self.b2 = np.zeros(out, np.float32)
        self.mu = np.zeros(dim, np.float32)
        self.sd = np.ones(dim, np.float32)
        self.rng = rng

    def __call__(self, x):
        h = np.maximum(0, ((np.asarray(x, np.float32) - self.mu) / self.sd) @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        return z / np.maximum(1e-8, np.linalg.norm(z, axis=-1, keepdims=True))

    def fit(self, X, spans, steps=1500, batch=24, views=4, tau=.1, lr=2e-3, decay=1e-3, drop=.2,
            done=None, every=300):
        """X: one (n, dim) array per tracklet. spans: first and last frame per tracklet.
        done(head) is checked every few hundred steps. Training stops when it is true.

        Contrastive loss: positives are views of one tracklet, negatives are
        tracklets that share a frame. Pairs with no constraint do not count.
        """
        rng = self.rng
        stacked = np.concatenate(X)
        self.mu = stacked.mean(0).astype(np.float32)
        self.sd = (stacked.std(0) + 1e-6).astype(np.float32)
        # Pack variable length tracklets once. A single draw can now sample
        # all views of a batch without building a list of small arrays.
        normalized = ((stacked - self.mu) / self.sd).astype(np.float32, copy=False)
        lengths = np.array([len(x) for x in X], dtype=np.int64)
        starts = lengths.cumsum() - lengths
        n = len(X)
        s = np.asarray(spans)
        overlap = _overlap(s)
        params = [self.W1, self.b1, self.W2, self.b2]
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        lo, hi = int(s[:, 0].min()), int(s[:, 1].max())
        # Every sampled identity occupies one contiguous block of views.
        # Their positions in the batch are fixed even as the identities vary.
        groups = np.repeat(np.arange(min(batch, n)), views)
        same = groups[:, None] == groups[None]
        pos = same & ~np.eye(len(groups), dtype=bool)
        target = pos / pos.sum(1, keepdims=True)
        for step in range(1, steps+1):
            # Start the batch at one frame so it holds known-different pairs.
            t = rng.integers(lo, hi+1)
            alive = (s[:, 0] <= t) & (t <= s[:, 1])
            rest = rng.permutation(np.flatnonzero(~alive))
            ids = np.concatenate([np.flatnonzero(alive), rest])[:batch]
            offsets = rng.integers(0, lengths[ids, None], size=(len(ids), views))
            x = normalized[(starts[ids, None] + offsets).ravel()]
            x *= ((rng.random(x.shape) >= drop) / (1-drop)).astype(np.float32)
            a = x @ self.W1 + self.b1
            h = np.maximum(0, a)
            z = h @ self.W2 + self.b2
            norm = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
            zn = z / norm
            owner = np.repeat(ids, views)
            diff = overlap[owner[:, None], owner]
            rows = diff.any(1)
            if not rows.any():
                continue
            logits = np.where(pos | diff, zn @ zn.T / tau, -np.inf)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(1, keepdims=True)
            g = (p - target) * rows[:, None] / rows.sum()
            dzn = (g + g.T) @ zn / tau
            dz = (dzn - zn * (dzn*zn).sum(1, keepdims=True)) / norm
            da = (dz @ self.W2.T) * (a > 0)
            grads = [x.T @ da, da.sum(0), h.T @ dz, dz.sum(0)]
            for i, (param, grad) in enumerate(zip(params, grads)):
                if param.ndim == 2:
                    param *= 1 - lr*decay
                m1[i] = .9*m1[i] + .1*grad
                m2[i] = .999*m2[i] + .001*grad*grad
                param -= (lr * (m1[i]/(1-.9**step)) / (np.sqrt(m2[i]/(1-.999**step)) + 1e-8)).astype(np.float32)
            if done is not None and step % every == 0 and done(self):
                self.trusted = True
                return self
        self.trusted = done is None or done(self)
        return self


class _Chain:
    __slots__ = ('start', 'last', 'velocity', 'size', 'area', 'end', 'views', 'path')

    def __init__(self, t, region):
        self.start = self.end = t
        self.last, self.size, self.area = region.point, region.size, region.area
        self.velocity = (0., 0.)
        self.views, self.path = [], [region.point]


def link_unique(chains, regions, t, width):
    """Extend each chain by the only region in its gate. Return the regions left over.

    A region wanted by two chains ends both: bodies that touch are ambiguous.
    """
    claims = {}
    active = [a for a, chain in enumerate(chains) if chain.end == t-1]
    if active and regions:
        c = [chains[a] for a in active]
        guess = np.array([(ch.last[0]+ch.velocity[0], ch.last[1]+ch.velocity[1]) for ch in c])
        size = np.array([ch.size for ch in c])
        area = np.array([max(1, ch.area) for ch in c])
        gate = np.maximum.reduce([np.full(len(c), 6.), .8*size,
                                  1.2*np.hypot(*np.array([ch.velocity for ch in c]).T),
                                  np.full(len(c), width/210.)])
        points = np.array([r.point for r in regions])
        rsize = np.array([r.size for r in regions], float)
        rarea = np.array([r.area for r in regions], float)
        dist = np.hypot(guess[:, None, 0]-points[None, :, 0], guess[:, None, 1]-points[None, :, 1])
        ratio = rsize[None]/size[:, None]
        grow = rarea[None]/area[:, None]
        ok = (dist <= gate[:, None]) & (.6 <= ratio) & (ratio <= 1.6) & (.45 <= grow) & (grow <= 2.2)
        for k in np.flatnonzero(ok.sum(1) == 1):
            claims.setdefault(int(np.flatnonzero(ok[k])[0]), []).append(active[k])
    joined = {}
    for b, owners in claims.items():
        if len(owners) == 1:
            joined[owners[0]] = b
    for a, b in joined.items():
        chain, region = chains[a], regions[b]
        chain.velocity = tuple(.6*(p-q) + .4*v for p, q, v in zip(region.point, chain.last, chain.velocity))
        chain.last, chain.end = region.point, t
        chain.size = .75*chain.size + .25*region.size
        chain.area = .8*chain.area + .2*region.area
        chain.path.append(region.point)
    return joined, set(claims)


class Learner:
    """Collect unambiguous tracklets while tracking runs, then fit a head.

    observe() is called once per frame with the regions the tracker found and,
    if available, the tracker's body chain of each region. The learner then
    does not link the bodies again. A tracklet is the part of a body chain in
    which every region is a clear, unsplit body.
    """

    def __init__(self, width, seed=0):
        self.width, self.seed = width, seed
        self.done = []
        self.active = {}                # body chain -> tracklet
        self.bodies = []                # own body chains, only without the tracker's

    def observe(self, t, regions, image, gain, chains=None):
        if chains is None:
            live = [c for c in self.bodies if c.end == t-1]
            joined, _ = link_unique(live, regions, t, self.width)
            by_region = {b: live[a] for a, b in joined.items()}
            chains = self.bodies = [by_region.get(b) or _Chain(t, r) for b, r in enumerate(regions)]
        active = {}
        for region, chain in zip(regions, chains):
            if region.split or region.contrast < 45 or region.size > .09*self.width:
                continue
            tracklet = self.active.get(chain) if chain.start < t else None
            if tracklet is None:
                active[chain] = _Chain(t, region)
                continue
            tracklet.end, tracklet.size, tracklet.area = t, chain.size, chain.area
            tracklet.path.append(region.point)
            # Keep small crops only. Describe them later, for kept tracklets.
            x, y, w, h = region.box
            tracklet.views.append((image[y:y+h, x:x+w].copy(), gain[y:y+h, x:x+w] > 20))
            if len(tracklet.views) >= 64:
                del tracklet.views[::2]
            active[chain] = tracklet
        for key, tracklet in self.active.items():
            if key not in active and self._usable(tracklet):
                self.done.append(tracklet)
        if len(self.done) > MAX_TRACKLETS:
            del self.done[:-MAX_TRACKLETS]
        self.active = active

    @staticmethod
    def _usable(tracklet):
        return (len(tracklet.path) >= 12 and len(tracklet.views) >= 6 and
                any(math.dist(tracklet.path[0], p) >= 3*tracklet.size for p in tracklet.path))

    def fit(self):
        """Return an AppearanceHead, or None with too few constraints."""
        keep = (self.done + [c for c in self.active.values() if self._usable(c)])[-MAX_TRACKLETS:]
        if len(keep) < MIN_TRACKLETS:
            return None
        spans = np.array([(c.start, c.end) for c in keep]).reshape(-1, 2)
        pairs = np.count_nonzero(_overlap(spans)) // 2
        if pairs < MIN_PAIRS:
            return None
        X = [np.stack([describe(*c.views[i]) for i in
                       np.linspace(0, len(c.views)-1, min(16, len(c.views)), dtype=int)]).astype(np.float32)
             for c in keep]
        head = AppearanceHead(X[0].shape[1], seed=self.seed).fit(
            X, spans, steps=2400, done=lambda h: trustworthy(h, X, spans), every=200)
        return head if head.trusted else None


def trustworthy(head, X, spans, floor=.75):
    """Refuse a head that does not separate its own constraints.

    The two halves of one tracklet must match above the floor. Tracklets in
    the same frame, which are different cars, must stay below it.
    """
    # Each view contributes to both checks. Encode it once with this head.
    if not any(len(x) >= 4 for x in X):
        return False
    embeddings = [head(x) for x in X]
    same = [float(mean_unit(e[:len(e)//2]) @ mean_unit(e[len(e)//2:]))
            for e in embeddings if len(e) >= 4]
    means = np.stack([mean_unit(e) for e in embeddings])
    overlap = np.triu(_overlap(spans), 1)
    diff = (means @ means.T)[overlap]
    if not len(diff):
        return False
    return float(np.mean(np.asarray(same) >= floor)) >= .9 and float(np.mean(diff >= floor)) <= .02


def mean_unit(e):
    m = e.mean(0)
    return m / max(1e-8, float(np.linalg.norm(m)))
