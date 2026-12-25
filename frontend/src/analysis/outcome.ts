import type { Result } from "../types";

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
