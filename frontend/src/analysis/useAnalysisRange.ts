import { useState } from "react";
import { clipRange } from "../activity/model";
import { rangeDetails } from "./range";
import type { EditorState } from "../library/recording";
import type { Result, Video } from "../types";
export function useAnalysisRange(
  { draft }: EditorState,
  v: Video,
  result: Result | null,
  frame: number,
  carCount: number,
) {
  const { first, last: savedEnd } = clipRange(v, result);
  const [start, setStart] = useState(draft?.start ?? first),
    [end, setEnd] = useState(draft?.end ?? savedEnd),
    [correcting, setCorrecting] = useState(draft?.correcting ?? false);
  const ranged = start > 0 || end < v.frames - 1;
  const awayFromStart = frame !== start && (ranged || carCount > 0);
  const resume =
    correcting &&
    carCount === 1 &&
    end === savedEnd &&
    start > first;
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
    details: rangeDetails(v, { start, end }),
  };
}
