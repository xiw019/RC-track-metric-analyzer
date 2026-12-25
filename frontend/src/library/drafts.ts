import { calibrationFrame, type EditorStep } from "../flow/navigation.ts";
import { tracksVersion, type EditorReport, type SavedSetup } from "./recording.ts";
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

export type Draft = Setup & { basis: string };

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
  const { id, width, height, frames, fps, source_start, source_end, lens } = video;
  return JSON.stringify([
    version, id, width, height, frames, fps, source_start, source_end, lens, saved,
    result && [result[tracksVersion], result.start_frame, result.end_frame, savedBoxes(result)],
  ]);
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
  if (draft.basis !== basis(video, result, snapshot)) return;
  const frame = calibrationFrame(draft.mode, draft.cal);
  return { ...draft, frame: frame ?? draft.start };
}
