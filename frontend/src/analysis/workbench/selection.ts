export type LapKey = { car: number; lap: number };
type Cars = readonly { laps: readonly { total: number; aligned: boolean }[] }[];

function same(left: LapKey, right: LapKey) {
  return left.car === right.car && left.lap === right.lap;
}

// Slot zero drives playback. Slot one is the reference for every delta.
// Additional laps share the distance axis without opening more video streams.
export function toggle(current: LapKey[], key: LapKey) {
  return current.some((item) => same(item, key))
    ? current.filter((item) => !same(item, key))
    : [...current, key];
}

export function promote(current: LapKey[], key: LapKey, slot: 0 | 1) {
  const next = [...current];
  const index = next.findIndex((item) => same(item, key));
  if (slot >= next.length || index === slot) return current;
  if (index < 0) {
    if (slot === 1) return current;
    return [key, ...current];
  }
  [next[slot], next[index]] = [next[index], next[slot]];
  return next;
}

// The report owns the order. Selection must never sort its rows in place.
export function rankLaps<T extends Cars[number]["laps"][number]>(cars: readonly { laps: readonly T[] }[]) {
  // Only a lap with its own distance trace can be compared. A car without one has the index -1.
  const rows = cars.flatMap(({ laps }, i) => laps.flatMap((l, j) => l.aligned ? { i, j, l } : []));
  const indices = cars.map(({ laps }) => laps.reduce(
    (best, lap, i) => lap.aligned && (best < 0 || lap.total < laps[best].total) ? i : best, -1,
  ));
  const best = cars.map(({ laps }, i) => laps[indices[i]]?.total);
  const order = cars.map((_, i) => i)
    .filter((i) => indices[i] >= 0)
    .sort((a, b) => best[a] - best[b]);
  let sorted: typeof rows | undefined;
  const byTime = () => sorted ??= [...rows].sort((a, b) => a.l.total - b.l.total);
  return { rows, byTime, indices, best, order, minimum: best[order[0]] };
}

export function fastest({ byTime, indices, order }: ReturnType<typeof rankLaps>) {
  const picks = indices.length === 1
    ? byTime().slice(0, 3).map(({ i, j }) => ({ car: i, lap: j }))
    : order.map((car) => ({ car, lap: indices[car] }));
  // Slot one supplies the reference for every delta.
  return picks.length > 1 ? promote(picks, picks[0], 1) : picks;
}
