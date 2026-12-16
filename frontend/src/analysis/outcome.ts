import type { Result } from "../types";

// Open on a real observation, never a prediction. Prefer the first stable
// stretch and fall back to the longest one if the clip is very short.
export function reviewFrame(result: Result, fps: number) {
  const samples = result.cars[0]?.samples ?? [];
  let best = result.start_frame,
    longest = 0;
  const minimum = Math.max(2, Math.ceil(fps / 4));
  for (let i = 0; i < samples.length;) {
    if (!samples[i].observed) {
      i++;
      continue;
    }
    const first = i++;
    while (
      i < samples.length &&
      samples[i].observed &&
      samples[i].frame === samples[i - 1].frame + 1
    )
      i++;
    const n = i - first;
    if (n > longest) {
      longest = n;
      best = samples[first + Math.floor(n / 2)].frame;
      if (n >= minimum) break;
    }
  }
  if (samples.some((s) => s.frame === best && s.g_total != null)) return best;
  return samples.find((s) => s.g_total != null)?.frame ?? best;
}

export function recoverySummary(res: Result) {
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
