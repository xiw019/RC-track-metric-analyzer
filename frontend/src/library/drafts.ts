import { clipRange } from "../activity/model.ts";
import type { Cal, Car, Result, Video } from "../types";

export const savedBoxes = (result: Result) =>
  result.cars.map(({ id, name, bbox }) => ({ id, name, bbox }));

type Setup = {
  start: number;
  end: number;
  cars: Car[];
  active: number;
  correcting: boolean;
  tiles: boolean;
  cal: Cal;
  mode: "select" | "review" | "scale" | "finish";
  returnTo: "select" | "review";
};

export type Draft = Setup & { basis: ReturnType<typeof basis> };

export function selectionChanged(
  video: Video,
  result: Result | null,
  setup: Pick<Setup, "start" | "end" | "cars" | "correcting">,
) {
  if (setup.correcting) return true;
  const { start, end, cars } = setup;
  const { first, last } = clipRange(video, result);
  const previous = result?.cars ?? [];
  if (start !== first || end !== last || cars.length !== previous.length)
    return true;
  return cars.some(({ id, name, bbox }, i) => {
    const car = previous[i];
    return (
      id !== car.id ||
      name !== car.name ||
      bbox.some((value, j) => value !== car.bbox[j])
    );
  });
}

// Only retain the editable inputs. Never keep a recording or its samples alive.
function basis(video: Video, result: Result | null, saved: Cal) {
  const { drive_mask, limits_checked, ...cal } = saved;
  return {
    recording: JSON.stringify([
      video.id,
      video.width,
      video.height,
      video.frames,
      video.source_start,
      video.source_end,
      video.lens,
      cal,
      result && [result.start_frame, result.end_frame, savedBoxes(result)],
    ]),
    limits:
      drive_mask || limits_checked
        ? JSON.stringify([limits_checked, drive_mask])
        : undefined,
  };
}

// Match the projection that owns the outline. Finish edits keep the same floor.
function projection(cal: Cal) {
  const { points, width, height, reference, tile_points, use_grid } = cal;
  return JSON.stringify([points, width, height, reference, tile_points, use_grid]);
}

export function captureDraft(
  video: Video,
  result: Result | null,
  saved: Cal,
  setup: Setup,
) {
  const edited = selectionChanged(video, result, setup);
  if (!edited && JSON.stringify(setup.cal) === JSON.stringify(saved)) return;
  return { ...setup, basis: basis(video, result, saved) };
}

export function restoreDraft(
  draft: Draft | undefined,
  video: Video,
  result: Result | null,
  saved: Cal,
) {
  if (!draft) return;
  const current = basis(video, result, saved);
  if (current.recording !== draft.basis.recording) return;
  let { cal } = draft;
  if (current.limits !== draft.basis.limits) {
    // A first check may finish after the driver leaves the recording.
    if (draft.basis.limits || !saved.limits_checked || !saved.points.length)
      return;
    if (
      !cal.drive_mask &&
      !cal.limits_checked &&
      projection(cal) === projection(saved)
    ) {
      const { finish, finish_reference } = cal;
      cal = { ...saved, finish };
      if (finish_reference !== saved.finish_reference) cal.finish_reference = finish_reference;
    }
  }
  const mode = draft.mode === "review" ? "select" : draft.mode;
  const frame =
    mode === "scale"
      ? cal.reference
      : mode === "finish"
        ? cal.finish_reference
        : draft.start;
  return { ...draft, basis: current, cal, mode, frame: frame ?? draft.start };
}
