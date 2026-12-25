import type { DriveMaskData } from "../calibration/maskGeometry";
import type { Point, Result, ResultCar } from "../types";

const missed = (cars: ResultCar[]) =>
  cars.reduce((total, car) => total + car.samples.filter((s) => !s.observed).length, 0);

/** Compare the measured frames, because the recovery passes count overlapping attempts. */
export function gapScanNotice(before: Result, after: Result) {
  const total = missed(before.cars);
  return `Gap scan finished. Recovered ${total - missed(after.cars)} of ${total} missed frames.`;
}

function distanceToRing([x, y]: Point, ring: Point[]) {
  return Math.min(...ring.map(([ax, ay], i) => {
    const [bx, by] = ring[(i + 1) % ring.length];
    const dx = bx - ax, dy = by - ay;
    const along = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy);
    const t = Math.max(0, Math.min(1, along));
    return Math.hypot(x - ax - t * dx, y - ay - t * dy);
  }));
}

/**
 * Tracking ignores everything outside the limits. Automatic limits run 16 cm outside
 * the rails, so a car centre within 10 cm of them is driving out of the covered area.
 * One exit can be a crash. Two or more mean that the outline cuts through a lane.
 */
export function limitsCutTrack(result: Result) {
  const outer = result.limits_applied && (result.limits ?? result.calibration?.drive_mask)?.outer;
  if (!outer || !outer.length) return false;
  const exits = result.cars.flatMap(({ samples }) => samples.filter((row, i) =>
    row.observed && row.world && samples[i + 1]?.observed === false &&
    distanceToRing(row.world, outer) <= 0.1));
  return exits.length > 1;
}

const limitsKey = (mask?: DriveMaskData | null) => mask?.outer.length ? JSON.stringify([mask.outer, mask.holes]) : "";

/** The driver changed the track limits after this tracking, so its positions still follow the old ones. */
export const limitsOutdated = ({ limits, calibration }: Pick<Result, "limits" | "calibration">) =>
  limits !== undefined && limitsKey(limits) !== limitsKey(calibration?.drive_mask);

function recoverySummary(res: Result) {
  const hits = res.recovery;
  return [
    hits?.device &&
      `RF-DETR · ${hits.device === "cuda" ? "GPU" : hits.fallback ? "CPU fallback" : "CPU"} · ${hits.confirmed ?? 0} confirmed`,
    res.bidirectional &&
      `Bidirectional · ${res.bidirectional.accepted} recovered`,
  ];
}

export function trackingNotice(res: Result) {
  return [
    "Tracking complete.",
    res.association?.reid &&
      `ReID matches · ${res.association.reid.reidentified}`,
    ...recoverySummary(res),
  ]
    .filter(Boolean)
    .join("  /  ");
}
