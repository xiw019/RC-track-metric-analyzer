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

export type Draft = Setup & { basis: string };

// Only retain the editable inputs. Never keep a recording or its samples alive.
function basis(video: Video, result: Result | null, saved: Cal) {
  return JSON.stringify([
    video.id,
    video.width,
    video.height,
    video.frames,
    video.lens,
    saved,
    result && [result.start_frame, result.end_frame, savedBoxes(result)],
  ]);
}

export function captureDraft(
  video: Video,
  result: Result | null,
  saved: Cal,
  setup: Setup,
) {
  const selectionChanged =
    setup.correcting ||
    setup.start !== (result?.start_frame ?? 0) ||
    setup.end !== (result?.end_frame ?? video.frames - 1) ||
    JSON.stringify(setup.cars) !==
      JSON.stringify(result ? savedBoxes(result) : []);
  const scaleChanged = JSON.stringify(setup.cal) !== JSON.stringify(saved);
  if (!selectionChanged && !scaleChanged) return;
  return { ...setup, basis: basis(video, result, saved) };
}

export function restoreDraft(
  draft: Draft | undefined,
  video: Video,
  result: Result | null,
  saved: Cal,
) {
  if (!draft || draft.basis !== basis(video, result, saved)) return;
  const mode = draft.mode === "review" ? "select" : draft.mode;
  const frame =
    mode === "scale"
      ? draft.cal.reference
      : mode === "finish"
        ? draft.cal.finish_reference
        : draft.start;
  return { ...draft, mode, frame: frame ?? draft.start };
}
