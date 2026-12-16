type Lap = { time: number[]; sec: number[]; total: number };

export function interpolate(arr: number[], x: number) {
  const j = Math.min(199, Math.max(0, Math.floor(x)));
  return arr[j] + (arr[j + 1] - arr[j]) * (x - j);
}

// Sector boundaries lie between samples on the 201 point distance axis.
export function elapsedAt(l: Lap, x: number) {
  const j = Math.floor(x);
  if (j === 66 || j === 133) {
    const z = j === 66 ? 200 / 3 : 400 / 3,
      t = l.sec[0] + (j === 133 ? l.sec[1] : 0);
    return x <= z
      ? l.time[j] + ((t - l.time[j]) * (x - j)) / (z - j)
      : t + ((l.time[j + 1] - t) * (x - z)) / (j + 1 - z);
  }
  return x >= 200 ? l.total : interpolate(l.time, x);
}

export function positionAt(l: Lap, t: number) {
  let lo = 0,
    hi = 200;
  for (let k = 0; k < 22; k++) {
    let m = (lo + hi) / 2;
    if (elapsedAt(l, m) < t) lo = m;
    else hi = m;
  }
  return hi;
}
