import type { Result, ResultCar } from "../types";

const missed = (cars: ResultCar[]) =>
  cars.reduce((total, car) => total + car.samples.filter((s) => !s.observed).length, 0);

/** Compare the measured frames, because the recovery passes count overlapping attempts. */
export function gapScanNotice(before: Result, after: Result) {
  const total = missed(before.cars);
  return `Gap scan finished. Recovered ${total - missed(after.cars)} of ${total} missed frames.`;
}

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
