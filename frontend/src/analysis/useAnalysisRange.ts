import { useState } from "react";
import { clipRange } from "../activity/model";
import type { EditorState } from "../library/recording";
import type { Result, Video } from "../types";
export function useAnalysisRange(
  { draft }: EditorState,
  v: Video,
  result: Result | null,
  frame: number,
  carCount: number,
) {
  const { first, last } = clipRange(v);
  const [start, setStart] = useState(
      draft?.start ?? result?.start_frame ?? first,
    ),
    [end, setEnd] = useState(draft?.end ?? result?.end_frame ?? last),
    [correcting, setCorrecting] = useState(draft?.correcting ?? false);
  const savedEnd = result?.end_frame ?? v.frames - 1;
  const ranged = start > 0 || end < v.frames - 1;
  const awayFromStart = frame !== start && (ranged || carCount > 0);
  const resume =
    correcting &&
    carCount === 1 &&
    end === savedEnd &&
    start > (result?.start_frame ?? 0);
  const firstEnd = Math.min(v.frames, Math.max(2, Math.round(30 * v.fps))) - 1;
  const rangeKind = !ranged
    ? "whole"
    : start === 0 && v.duration > 40 && end === firstEnd
      ? "first"
      : "part";
  function resetRange(first: number, last: number, correct = false) {
    setStart(first);
    setEnd(last);
    setCorrecting(correct);
  }
  return {
    start,
    end,
    correcting,
    setStart,
    setCorrecting,
    resetRange,
    savedEnd,
    ranged,
    awayFromStart,
    resume,
    firstEnd,
    rangeKind,
  };
}
