import { clipRange } from "../activity/model.ts";
import type { Video } from "../types";

type Source = Pick<Video, "frames" | "fps" | "source_start" | "source_end">;
type AnalysisRange = { start: number; end: number; correcting: boolean };

// Frame numbers stay absolute and both endpoints are included.
export function validRange(video: Source, start: number, end: number) {
  const { first, last } = clipRange(video);
  return (
    Number.isSafeInteger(start) &&
    Number.isSafeInteger(end) &&
    start >= first &&
    start < end &&
    end <= last
  );
}

// Redrawing a car on the correction frame keeps the pending resume.
export function selectionStart(range: AnalysisRange, start: number) {
  return start === range.start ? range : { start, end: range.end, correcting: false };
}

export function editRange(
  video: Source,
  current: AnalysisRange,
  start: number,
  end: number,
  carCount: number,
  confirmClear: () => boolean,
): {
  status: "rejected" | "unchanged" | "changed" | "cleared";
  range: AnalysisRange;
} {
  if (!validRange(video, start, end)) return { status: "rejected", range: current };
  if (start === current.start && end === current.end)
    return { status: "unchanged", range: current };
  const clear = start !== current.start && carCount > 0;
  if (clear && !confirmClear()) return { status: "rejected", range: current };
  return {
    status: clear ? "cleared" : "changed",
    range: { start, end, correcting: false },
  };
}

export const durationFrames = (fps: number, seconds: number) =>
  Math.max(2, Math.round(seconds * fps));

export function durationEnd(video: Source, frame: number, seconds: number) {
  if (!Number.isFinite(seconds) || seconds <= 0) return;
  const { last } = clipRange(video);
  const end = Math.min(last, frame + durationFrames(video.fps, seconds) - 1);
  return validRange(video, frame, end) ? end : undefined;
}

export function rangeDetails(
  video: Source,
  { start, end }: { start: number; end: number },
) {
  const { first, last } = clipRange(video);
  const clipped = first > 0 || last < video.frames - 1;
  const firstEnd =
    (last - first + 1) / video.fps > 40
      ? durationEnd(video, first, 30)
      : undefined;
  let kind: "whole" | "first" | "part" = "part";
  if (start === first && end === last) kind = "whole";
  else if (start === first && end === firstEnd) kind = "first";
  return { first, last, clipped, kind, firstEnd };
}
