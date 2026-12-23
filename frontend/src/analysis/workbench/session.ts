import { bySamples } from "../../replay/paths.ts";
import { speedCeiling } from "../../replay/speedColors.ts";
import { clipRange } from "../../activity/model.ts";
import type { Result, Sample, Video } from "../../types";

// Keep the source clock even for sparse clips. A correction replaces the sample
// array. Renaming a car or revisiting the editor can reuse its frame index.
export function frameIndex(frames: number) {
  return bySamples((rows) => {
    const samples = new Array<Readonly<Sample> | null>(frames).fill(null);
    let hasSpeed = false;
    for (const sample of rows) {
      if (!sample.observed) continue;
      samples[sample.frame] = sample;
      hasSpeed ||= Number.isFinite(sample.speed);
    }
    return { samples, hasSpeed };
  });
}

// All recordings share one timeline. Aligned traces unlock comparison only
// when every recorded lap is represented, including laps from slower cars.
export function recordingSession(
  v: Video,
  r: Result | null,
  index = frameIndex(v.frames),
) {
  const chrono = r?.chrono,
    bird = r?.bird,
    calibration = r?.calibration ?? v.calibration;
  const ceiling = r ? (speedCeiling(r.cars) ?? 3) : 3;
  let count = 0,
    complete = true,
    hasSpeed = false;
  const cars = (r?.cars ?? []).map((car) => {
    const measured = chrono?.cars?.[String(car.id)];
    const frames = index(car.samples);
    hasSpeed ||= frames.hasSpeed;
    if (!car.laps.length) complete = false;
    const laps = car.laps.map((l) => {
      count++;
      const trace = measured?.laps?.[String(l.lap_number)];
      if (
        !trace ||
        !validSeries(trace.time, 201) ||
        !validSeries(trace.speed, 201) ||
        !validSeries(trace.sectors, 3) ||
        !Number.isFinite(l.lap_time) ||
        l.lap_time <= 0 ||
        l.end_frame <= l.start_frame ||
        trace.time.some((t, i) => i > 0 && t < trace.time[i - 1])
      )
        complete = false;
      return {
        n: l.lap_number,
        start: l.start_time ?? l.start_frame / v.fps,
        end: l.end_time ?? l.end_frame / v.fps,
        total: l.lap_time,
        miss: l.missing_frames ?? 0,
        est: !!l.estimated,
        sec: trace?.sectors,
        time: trace?.time,
        speed: trace?.speed,
      };
    });
    return {
      name: car.name,
      stats: car.stats,
      samples: frames.samples,
      laps,
      average: measured?.stats?.average,
      consistency: measured?.stats?.consistency,
      // Held peaks are steadier than single-frame maxima.
      peak: measured?.top_speed ?? car.stats.top_speed,
      maxG: measured?.max_g,
    };
  });
  const aligned =
    complete &&
    count >= 2 &&
    !!bird &&
    !!chrono &&
    Number.isFinite(chrono.length) &&
    (chrono.length ?? 0) > 0 &&
    chrono.path?.length === 201 &&
    chrono.path.every((p) => validSeries(p, 2));
  return {
    basic: !aligned,
    key: v.id,
    title: v.name.replace(/^[a-f0-9]{8}_/i, ""),
    fps: v.fps,
    frames: v.frames,
    ...clipRange(v, r),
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
    length: chrono?.length,
    path: chrono?.path,
  };
}
function validSeries(series: unknown, length: number) {
  return (
    Array.isArray(series) &&
    series.length === length &&
    series.every(Number.isFinite)
  );
}
