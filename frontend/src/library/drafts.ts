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

export type Draft = Setup & { basis: string };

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
  return JSON.stringify([
    video.id,
    video.width,
    video.height,
    video.frames,
    video.source_start,
    video.source_end,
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
