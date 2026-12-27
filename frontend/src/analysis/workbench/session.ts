import { bySamples, sampleAtFrame, samplesBetween } from "../../replay/paths.ts";
import { speedCeiling } from "../../replay/speedColors.ts";
import { clipRange } from "../../activity/model.ts";
import type { BirdProjection, Point, Result, Sample, Video } from "../../types";
import type { ReportOwner } from "../../library/recording";

// Source frame numbers belong to the observations, independent of video
// duration or playback rate. A correction replaces the sample array.
export const frameIndex = bySamples((rows) => {
  let ordered = true;
  let complete = true;
  let hasSpeed = false;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    if (i && row.frame <= rows[i - 1].frame) ordered = false;
    if (!row.observed) complete = false;
    else hasSpeed ||= Number.isFinite(row.speed);
  }

  let observed = complete ? rows : rows.filter((row) => row.observed);
  if (!ordered) {
    // Preserve the last observed value at a repeated frame without editing the report.
    const latest = new Map<number, Sample>();
    for (const row of observed) latest.set(row.frame, row);
    observed = [...latest.values()].sort((a, b) => a.frame - b.frame);
  }
  // Retain direct lookup on dense timelines even when a car was temporarily lost.
  const timeline = ordered ? rows : observed;
  const first = timeline[0]?.frame ?? 0;
  const dense = timeline.at(-1)?.frame === first + timeline.length - 1;
  return {
    observed,
    contiguous: dense && observed === timeline,
    hasSpeed,
    atFrame(frame: number) {
      const row = dense ? timeline[frame - first] : sampleAtFrame(timeline, frame);
      return row?.observed ? row : null;
    },
    range: (first: number, endExclusive: number) =>
      samplesBetween(observed, first, endExclusive),
  };
});

// Manual calibration can anchor the grid at a corner other than world (0, 0).
// maskOrigin is the floor position in metres at the top left of the image.
function overheadOrigin({ maskOrigin, gridOrigin, ppm }: BirdProjection): Point {
  return maskOrigin ? [-maskOrigin[0] * ppm, -maskOrigin[1] * ppm] : gridOrigin;
}

/** The default finish line in map pixels. The report has it in floor metres. */
export function automaticLine({ bird, finish }: Pick<Result, "bird" | "finish">): Point[] {
  if (!bird || !finish.default || !finish.world) return [];
  const [left, top] = overheadOrigin(bird);
  return finish.world.map(([x, y]) => [left + x * bird.ppm, top + y * bird.ppm]);
}

// All recordings share one timeline. The map and G need the floor scale only.
// A lap needs its own trace for comparison, so a lost car never hides the others.
export function recordingSession(v: Video, r: Result | null, version?: string, owner?: ReportOwner) {
  const chrono = r?.chrono,
    bird = r?.bird,
    calibration = r?.calibration ?? v.calibration;
  const ceiling = r ? (speedCeiling(r.cars) ?? 3) : 3;
  const length = chrono?.length;
  const measuredPath = length != null && Number.isFinite(length) && length > 0 &&
    chrono?.path?.length === 201 && chrono.path.every((p) => validSeries(p, 2)) ? chrono.path : undefined;
  let hasSpeed = false;
  const cars = (r?.cars ?? []).map((car) => {
    const measured = chrono?.cars?.[String(car.id)];
    const samples = frameIndex(car.samples);
    hasSpeed ||= samples.hasSpeed;
    // A span in which the car was lost has no lap time to compare.
    const timed = car.laps.flatMap((lap) => lap.lap_time == null ? [] : { ...lap, lap_time: lap.lap_time });
    const laps = timed.map((l) => {
      const trace = measured?.laps?.[String(l.lap_number)];
      const aligned = !!bird && !!measuredPath && !!trace &&
        validSeries(trace.time, 201) &&
        validSeries(trace.speed, 201) &&
        validSeries(trace.sectors, 3) &&
        Number.isFinite(l.lap_time) &&
        l.lap_time > 0 &&
        l.end_frame > l.start_frame &&
        trace.time.every((t, i) => i === 0 || t >= trace.time[i - 1]);
      return {
        n: l.lap_number,
        start: l.start_time ?? l.start_frame / v.fps,
        end: l.end_time ?? l.end_frame / v.fps,
        total: l.lap_time,
        miss: l.missing_frames ?? 0,
        est: !!l.estimated,
        aligned,
        sec: trace?.sectors,
        time: trace?.time,
        braking: trace?.braking ?? [],
      };
    });
    return {
      id: car.id,
      name: car.name,
      samples,
      laps,
      ideal: measured?.ideal?.sectors,
    };
  });
  return {
    /** The floor scale gives the racing lines and G of every car, with or without laps. */
    mapped: !!bird && cars.length > 0,
    /** No lap can be shown by distance. */
    basic: !cars.some((car) => car.laps.some((lap) => lap.aligned)),
    key: v.id,
    revision: version?.split(/[:.]/, 1)[0],
    version,
    owner,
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
    hasFinish: r?.finish.placed ?? false,
    image: bird?.image,
    // The virtual circuit needs the projection and track limits.
    bird,
    limits: calibration?.drive_mask?.outer,
    origin: bird && overheadOrigin(bird),
    ppm: bird?.ppm,
    finish: bird?.finish.length ? bird.finish : r ? automaticLine(r) : [],
    turns: chrono?.corners ?? [],
    length,
    path: measuredPath,
  };
}
function validSeries(series: unknown, length: number) {
  return (
    Array.isArray(series) &&
    series.length === length &&
    series.every(Number.isFinite)
  );
}
