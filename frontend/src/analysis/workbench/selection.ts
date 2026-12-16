export type LapKey = { car: number; lap: number };
type Cars = readonly { laps: readonly { total: number }[] }[];

export function same(left: LapKey, right: LapKey) {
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

export function fastest(cars: Cars) {
  const best = cars
    .flatMap(({ laps }, car) => {
      const times = laps
        .map(({ total }, lap) => ({ total, lap, car }))
        .sort((a, b) => a.total - b.total);
      return times.slice(0, cars.length === 1 ? 3 : 1);
    })
    .sort((a, b) => a.total - b.total)
    .map(({ car, lap }) => ({ car, lap }));
  // Keep the fastest lap as the reference when comparing several laps.
  return best.length > 1 ? promote(best, best[0], 1) : best;
}
