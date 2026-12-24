import { useState } from "react";
import { clipRange } from "../activity/model";
import type { DraftCar } from "../library/drafts";
import type { EditorState } from "../library/recording";
import type { Result, Video } from "../types";
import { carSelection, editCars, reportBoxes } from "./carSelection";
import { editRange, rangeDetails, selectionStart } from "./range";
import { selectionFrame } from "./selection";
import { canResume } from "./trackingRequest";

function savedDraft(video: Video, result: Result | null) {
  const { first: start, last: end } = clipRange(video, result);
  return {
    range: { start, end, correcting: false },
    selection: carSelection(result ? reportBoxes(result) : []),
  };
}

// A selection belongs to its start frame. Change both in the same transition.
export function useAnalysisDraft({ draft, video, result }: EditorState, frame: number) {
  const [{ range, selection }, setDraft] = useState(() => draft ? {
    range: { start: draft.start, end: draft.end, correcting: draft.correcting },
    selection: carSelection(draft.cars, draft.active),
  } : savedDraft(video, result));
  const { cars, active, boxTool } = selection;
  const inputs = { ...range, cars, active };
  const { start, end } = range;
  const savedEnd = clipRange(video, result).last;
  const scanFrame = selectionFrame(frame, start, start > 0 || end < video.frames - 1, cars.length);

  function edit(action: Parameters<typeof editCars>[1]) {
    setDraft((current) => {
      const next = editCars(current.selection, action);
      if (next === current.selection) return current;
      const unlink = action.type === "remove" && current.range.correcting &&
        current.selection.cars.some((car) => car.reportId === action.id);
      return { selection: next, range: unlink ? { ...current.range, correcting: false } : current.range };
    });
  }

  function changeRange(first: number, last: number, confirmClear: () => boolean) {
    const next = editRange(video, range, first, last, cars.length, confirmClear);
    if (next.status !== "rejected") setDraft({
      range: next.range,
      selection: next.status === "cleared" ? carSelection() : editCars(selection, { type: "cancel" }),
    });
    return next.status;
  }

  return {
    inputs,
    boxTool,
    savedEnd,
    scanFrame,
    changeRange,
    awayFromStart: frame !== scanFrame,
    details: rangeDetails(video, range),
    resume: canResume({ ...inputs, result, savedEnd }),
    redraw: cars.find((car) => car.id === boxTool?.id),
    removeCar: (id: number) => edit({ type: "remove", id }),
    renameSelected: (id: number, name: string, previous?: string) => edit({ type: "rename", id, name, previous }),
    focusSelection: (id: number) => edit({ type: "focus", id }),
    beginBox: (id?: number) => edit({ type: "begin", frame: scanFrame, id }),
    cancelBox: () => edit({ type: "cancel" }),
    restore: (report: Result) => setDraft(savedDraft(video, report)),
    reselect: () => setDraft({
      range: { start: frame, end: savedEnd, correcting: result?.cars.length === 1 },
      selection: carSelection(),
    }),
    acceptSelection: (next: { cars: DraftCar[]; active: number }) => setDraft({
      range: selectionStart(range, frame),
      selection: editCars(selection, { type: "replace", ...next }),
    }),
  };
}
