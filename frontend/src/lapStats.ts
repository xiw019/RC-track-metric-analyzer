/** Compute the mean across completed laps, including when Stints differ in length. */
export function lapStats(rows: { laps: { duration: number }[] }[]) {
  let laps = 0;
  let total = 0;
  let best = Infinity;
  for (const row of rows) {
    for (const { duration } of row.laps) {
      laps++;
      total += duration;
      best = Math.min(best, duration);
    }
  }
  return { laps, best, average: laps ? total / laps : null };
}

export const seconds = (s?: number | null, digits = 3) =>
  s == null || !Number.isFinite(s) ? "—" : s.toFixed(digits);
