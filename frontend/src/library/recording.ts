import type { Video, Result, Job, Cal } from "../types";
import type { restoreDraft } from "./drafts";

export type AnalysisChoice = Pick<Video, "id" | "name">;

export type EditorState = {
  runs: AnalysisChoice[];
  fresh?: boolean;
  video: Video;
  result: Result | null;
  job?: Job;
  draft?: ReturnType<typeof restoreDraft>;
};
const emptyCal: Cal = { width: 0.5, height: 0.5, points: [], finish: [] };
export const recordingCal = (video: Video): Cal =>
  video.calibration ?? { ...emptyCal, ...video.timing };

// A limits check can change the outline without changing these inputs.
export function calibrationInputs(video: Video, saved: Cal) {
  const { drive_mask, limits_checked, ...cal } = saved;
  return [
    video.id,
    video.width,
    video.height,
    video.frames,
    video.fps,
    video.source_start,
    video.source_end,
    video.lens,
    saved.use_grid && video.grid,
    cal,
  ];
}

export function completedLimits(video: Video, saved: Cal, latest: Video) {
  const current = latest.calibration;
  if (!current?.limits_checked || saved.limits_checked || saved.drive_mask)
    return null;
  const before = JSON.stringify(calibrationInputs(video, saved));
  const after = JSON.stringify(calibrationInputs(latest, current));
  return before === after ? current : null;
}
