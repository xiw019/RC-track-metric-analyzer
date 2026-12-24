import { calibrationFrame, type EditorStep } from "../flow/navigation.ts";
import { calibrationInputs, tracksVersion, type EditorReport, type SavedSetup } from "./recording.ts";
import { clipRange } from "../activity/model.ts";
import type { Cal, Car, Result, Video } from "../types";

// A reused slot has no link to the car in the previous report.
export type DraftCar = Car & { reportId?: number };

export const savedBoxes = ({ cars }: { cars: Car[] }) =>
  cars.map(({ id, name, bbox }) => ({ id, name, bbox }));

export type AnalysisInputs = {
  start: number;
  end: number;
  cars: DraftCar[];
  correcting: boolean;
};

type Setup = EditorStep & AnalysisInputs & {
  active: number;
  tiles: boolean;
  cal: Cal;
};

export type Draft = Setup & { basis: ReturnType<typeof basis> };

export function selectionChanged(
  video: Video,
  result: Result | null,
  setup: AnalysisInputs,
) {
  if (setup.correcting) return true;
  const { start, end, cars } = setup;
  const { first, last } = clipRange(video, result);
  const previous = result?.cars ?? [];
  if (start !== first || end !== last || cars.length !== previous.length)
    return true;
  return cars.some(({ id, name, bbox, reportId }, i) => {
    const car = previous[i];
    return (
      reportId !== car.id ||
      id !== car.id ||
      name !== car.name ||
      bbox.some((value, j) => value !== car.bbox[j])
    );
  });
}

// Only retain the editable inputs. Never keep a recording or its samples alive.
function basis(video: Video, result: EditorReport | null, { data: saved, version }: SavedSetup) {
  const { drive_mask, limits_checked } = saved;
  return {
    version,
    recording: JSON.stringify([
      ...calibrationInputs(video, saved),
      result && [result[tracksVersion], result.start_frame, result.end_frame, savedBoxes(result)],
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

export function calibrationDraft(cal: Cal | undefined, saved: Cal) {
  if (cal && cal !== saved && JSON.stringify(cal) !== JSON.stringify(saved)) return cal;
}

export function captureDraft(
  video: Video,
  result: EditorReport | null,
  snapshot: SavedSetup,
  setup: Setup,
) {
  const edited = selectionChanged(video, result, setup);
  if (!edited && !calibrationDraft(setup.cal, snapshot.data)) return;
  return { ...setup, basis: basis(video, result, snapshot) };
}

export function restoreDraft(
  draft: Draft | undefined,
  video: Video,
  result: EditorReport | null,
  snapshot: SavedSetup,
) {
  if (!draft) return;
  const current = basis(video, result, snapshot);
  if (current.recording !== draft.basis.recording) return;
  const saved = snapshot.data;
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
  } else if (current.version !== draft.basis.version) return;
  const mode = draft.mode === "review" ? "select" : draft.mode;
  const frame = calibrationFrame(mode, cal);
  return { ...draft, basis: current, cal, mode, frame: frame ?? draft.start };
}
