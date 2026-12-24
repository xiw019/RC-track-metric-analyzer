import { useState } from "react";
import { clipRange } from "../activity/model";
import { editRange, rangeDetails, selectionStart } from "./range";
import type { DraftCar } from "../library/drafts";
import { canResume } from "./trackingRequest";
import { selectionFrame } from "./selection";
import type { EditorReport, EditorState } from "../library/recording";
import type { Video } from "../types";
export function useAnalysisRange(
  { draft }: EditorState,
  v: Video,
  result: EditorReport | null,
  frame: number,
  cars: DraftCar[],
) {
  const carCount = cars.length;
  const { first, last: savedEnd } = clipRange(v, result);
  const [range, setRange] = useState(() => ({
    start: draft?.start ?? first,
    end: draft?.end ?? savedEnd,
    correcting: draft?.correcting ?? false,
  }));
  const { start, end } = range;
  const ranged = start > 0 || end < v.frames - 1;
  const scanFrame = selectionFrame(frame, start, ranged, carCount);
  const resume = canResume({ ...range, cars, result, savedEnd });
  function resetRange(start: number, end: number, correcting = false) {
    setRange({ start, end, correcting });
  }
  function setSelectionStart(frame: number) {
    setRange((current) => selectionStart(current, frame));
  }
  function changeRange(first: number, last: number, confirmClear: () => boolean) {
    const next = editRange(v, range, first, last, carCount, confirmClear);
    if (next.range !== range) setRange(next.range);
    return next.status;
  }
  return {
    ...range,
    setSelectionStart,
    changeRange,
    resetRange,
    savedEnd,
    ranged,
    scanFrame,
    awayFromStart: frame !== scanFrame,
    resume,
    details: rangeDetails(v, range),
  };
}
