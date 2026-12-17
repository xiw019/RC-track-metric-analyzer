import {
  speedCeiling,
  speedColor,
  speedFraction,
  trendFor,
} from "../../replay/speedColors.ts";
import type { Result, Video } from "../../types";

type FrameSample = [
  x: number,
  y: number,
  worldX: number | null,
  worldY: number | null,
  speed: number | null,
  acceleration: number | null,
  longitudinalG: number | null,
  lateralG: number | null,
  speedColor: string,
  trendColor: string,
  box: number[],
];

function frameSamples(v: Video, car: Result["cars"][number], ceiling: number) {
  const samples = new Array<FrameSample | null>(v.frames).fill(null);
  for (const s of car.samples) {
    if (!s.observed) continue;
    samples[s.frame] = [
      s.x,
      s.y,
      s.world?.[0] ?? null,
      s.world?.[1] ?? null,
      s.speed,
      s.accel ?? null,
      s.g_long ?? null,
      s.g_lat ?? null,
      speedColor(speedFraction(s.speed, ceiling)),
      trendFor(s).color,
      s.bbox,
    ];
  }
  return samples;
}

// All recordings share one timeline. Two timed laps and an overhead view open
// the full report. Comparison needs distance data, so it is decided per lap: a
// parked car or one broken lap never hides the other laps.
export function recordingSession(v: Video, r: Result | null) {
  const chrono = r?.chrono,
    bird = r?.bird,
    calibration = r?.calibration ?? v.calibration;
  const ceiling = r ? (speedCeiling(r.cars) ?? 3) : 3;
  const measurable =
    Number.isFinite(chrono?.length) &&
    (chrono?.length ?? 0) > 0 &&
    chrono?.path?.length === 201 &&
    chrono.path.every((p) => validSeries(p, 2));
  let count = 0,
    hasSpeed = false;
  const cars = (r?.cars ?? []).map((car) => {
    const measured = chrono?.cars?.[String(car.id)];
    const samples = frameSamples(v, car, ceiling);
    if (!hasSpeed)
      hasSpeed = car.samples.some(
        (s) => s.observed && Number.isFinite(s.speed),
      );
    const laps = car.laps.map((l) => {
      count++;
      const trace = measured?.laps?.[String(l.lap_number)];
      const traced =
        measurable &&
        !!trace &&
        validSeries(trace.time, 201) &&
        validSeries(trace.speed, 201) &&
        validSeries(trace.sectors, 3) &&
        Number.isFinite(l.lap_time) &&
        l.lap_time > 0 &&
        l.end_frame > l.start_frame &&
        !trace.time.some((t, i) => i > 0 && t < trace.time[i - 1]);
      return {
        n: l.lap_number,
        start: l.start_time ?? l.start_frame / v.fps,
        end: l.end_time ?? l.end_frame / v.fps,
        total: l.lap_time,
        miss: l.missing_frames ?? 0,
        est: !!l.estimated,
        traced,
        sec: traced ? trace.sectors : undefined,
        time: traced ? trace.time : undefined,
        speed: traced ? trace.speed : undefined,
      };
    });
    return {
      name: car.name,
      stats: car.stats,
      samples,
      laps,
      average: measured?.stats?.average,
      consistency: measured?.stats?.consistency,
      // Held peaks are steadier than single-frame maxima.
      peak: measured?.top_speed ?? car.stats.top_speed,
      maxG: measured?.max_g,
    };
  });
  return {
    basic: count < 2 || !bird || !chrono,
    key: v.id,
    title: v.name.replace(/^[a-f0-9]{8}_/i, ""),
    fps: v.fps,
    frames: v.frames,
    first: r?.start_frame ?? v.source_start ?? 0,
    last: r?.end_frame ?? v.source_end ?? v.frames - 1,
    duration: v.duration,
    width: v.width,
    height: v.height,
    cars,
    ceiling,
    hasSpeed,
    hasCalibration: !!calibration?.points?.length,
    hasFinish:
      (calibration?.finish ?? r?.timing?.finish ?? v.timing?.finish)?.length ===
      2,
    image: bird?.image,
    // The virtual circuit needs the projection and track limits.
    bird,
    limits: calibration?.drive_mask?.outer,
    origin: bird?.gridOrigin,
    ppm: bird?.ppm,
    finish: bird?.finish ?? [],
    turns: chrono?.corners ?? [],
    length: measurable ? chrono?.length : undefined,
    path: measurable ? chrono?.path : undefined,
  };
}
function validSeries(series: unknown, length: number) {
  return (
    Array.isArray(series) &&
    series.length === length &&
    series.every(Number.isFinite)
  );
}
