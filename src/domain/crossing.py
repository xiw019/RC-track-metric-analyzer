"""Finite gate geometry shared by capture and recorded-frame clocks."""
from math import hypot, isfinite


class FinishLine:
    def __init__(self, a, b):
        self.a = a
        self.dx, self.dy = b[0] - a[0], b[1] - a[1]
        self.length = hypot(self.dx, self.dy)
        self.square = self.dx**2 + self.dy**2

    def coordinates(self, point):
        """Normalized position along the line and signed perpendicular offset."""
        x, y = point[0] - self.a[0], point[1] - self.a[1]
        if not (isfinite(x) and isfinite(y) and isfinite(self.square) and self.square > 1e-16):
            return None
        u = (self.dx*x + self.dy*y) / self.square
        v = (self.dx*y - self.dy*x) / self.square
        return u, 0. if abs(v) < 1e-10 else v


def passage(prior_side, previous, current):
    """Return (crossing fraction or None, interrupted by sliding along the gate)."""
    pu, pv = previous
    u, v = current
    if pv * v < 0:
        fraction = pv / (pv - v)
        if -1e-10 <= pu + fraction * (u - pu) <= 1 + 1e-10:
            return fraction, False
    elif pv == 0:
        # A touch counts only after a measured point on the opposite side.
        if prior_side * v < 0 and -1e-10 <= pu <= 1 + 1e-10:
            return 0., False
        if v == 0 and max(pu, u) >= 0 and min(pu, u) <= 1:
            return None, True
    return None, False
