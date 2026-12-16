import type { Video, Result, Job, Cal } from "../types";
import type { restoreDraft } from "./drafts";

export type Session = {
  fresh?: boolean;
  video: Video;
  result: Result | null;
  job?: Job;
  draft?: ReturnType<typeof restoreDraft>;
};
const emptyCal: Cal = { width: 0.5, height: 0.5, points: [], finish: [] };
export const recordingCal = (video: Video): Cal =>
  video.calibration ?? { ...emptyCal, ...video.timing };
