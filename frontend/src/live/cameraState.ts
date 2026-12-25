import type { Choice, Track } from "./LiveMetric";
import type { TrackState } from "../TrackNotice";
import type { Now } from "../analysis/metrics";
import type { Car, Point } from "../types";
export type { Point } from "../types";
export type Box = Car["bbox"];
type Lap = { number: number; time: number; estimated: boolean };
export type LiveCar = {
  id: number;
  name: string;
  laps: Lap[];
  count?: number;
  review?: boolean;
  best: number | null;
  current: number | null;
  position: { bbox: Box; observed: boolean } | null;
};
export type TimingIssue = "interrupted" | "unconfirmed" | "storage_full";
export type Status = {
  state: "waiting" | "live";
  activity_id: string;
  capture_id: string;
  device: string | null;
  preview_id?: string;
  retrying_camera?: boolean;
  has_saved_finish?: boolean;
  can_save: boolean;
  automatic?: boolean;
  identifying?: number;
  timing_health?: {
    saved_at: number | null;
    free_bytes: number | null;
    exits: { id: number; count: number; review: boolean }[];
  };
  timing_failed?: boolean;
  timing_failure?: "storage_full";
  photo_limit_reached?: boolean;
  run_id?: string;
  run_name?: string;
  scope?: "all" | "selected";
  engine?: string;
  processed_fps?: number;
  delay?: number;
  selected_only?: boolean;
  choices?: Choice[];
  track?: Track;
  storage?: keyof typeof policies;
  addresses: string[];
  port: number;
  key: string;
  refused: number;
  width: number;
  height: number;
  fps: number | null;
  seconds: number;
  area: Point[];
  finish: Point[];
  /** The system chose the finish line that times the laps. */
  finish_default?: boolean;
  cars: LiveCar[];
  /** The live reading of each car on track. */
  now?: Now[];
  unlinked_clips?: string[];
  tracking: boolean;
  error: string;
  recordings: number;
};
/** Marks drawn for automatic timing and not yet saved. */
export type CameraDraft = { mode: "area" | "finish"; points: Point[] };
export type Mode = CameraDraft["mode"];

export const policies = {
  photos: "Automatic · timing and car photos",
  data: "Automatic · data only",
  activity: "Automatic · driving clips",
  continuous: "Automatic · all video",
};

export const colors = [
  "#62dfa2",
  "#ff796d",
  "#e59ed5",
  "#8ce2ea",
  "#ffcb65",
  "#ceacff",
];

const hints = {
  area: "Click around the outside of the track, then choose Save area.",
  finish: "Click both ends of the finish line.",
};
const confirmMarks = "Confirm the track area before starting.";

/** A driver may still draw a line while timing runs without one of their own. */
export function linePending(s: Status) {
  return s.tracking && (!s.finish.length || !!s.finish_default);
}

export function startLine(s: Status) {
  if (!linePending(s)) return "";
  return s.finish.length
    ? "Finish line chosen automatically."
    : "Choosing a finish line…";
}

export function cameraHint(s: Status, mode?: Mode) {
  if (mode) return hints[mode];
  const line = startLine(s);
  if (line) return line;
  if (s.track || s.selected_only || (s.run_id && s.tracking)) return "";
  if (s.state === "live" && !s.area.length)
    return "Mark the track area first.";
  return s.tracking ? "Automatic timing saves as you drive." : confirmMarks;
}

export function cameraLabel(s: Status, visible = true) {
  if (s.retrying_camera) return "Reconnecting camera…";
  if (s.preview_id && s.state === "live" && !visible) return "Opening camera…";
  if (s.state !== "live") {
    if (!s.device) return "Waiting for the phone";
    return s.error ? "Camera stopped" : "Opening camera…";
  }
  if (isPreview(s)) return "Live preview";
  if (!s.automatic) return "Recording video";
  if (!s.tracking) return "Live";
  return s.cars.length ? "Timing" : "Finding cars";
}

export function hasRecentFrame(s: Status) {
  return s.state === "live" && !s.retrying_camera && (s.delay ?? 0) <= 1;
}

export function identifyingCount(s: Status) {
  if (
    !s.automatic ||
    !s.tracking ||
    s.selected_only ||
    s.timing_failed ||
    !hasRecentFrame(s)
  )
    return 0;
  return s.identifying ?? 0;
}

export function frameWarning(s: Status) {
  if (s.state !== "live" || s.retrying_camera) return "";
  if (!hasRecentFrame(s)) return "Camera frames delayed";
  if (s.processed_fps != null && s.processed_fps < 10)
    return "Low frame rate. Timing may be inaccurate.";
  return "";
}

export function freeSpace(bytes?: number | null) {
  if (bytes == null) return "Unknown";
  if (bytes === 0) return "0 B";
  if (bytes < 1e6) return "<1 MB";
  if (bytes < 1e9) return Math.floor(bytes / 1e6) + " MB";
  return (bytes / 1e9).toFixed(1) + " GB";
}

export function isPreview(s: Status) {
  return !!s.preview_id || (!!s.automatic && !s.tracking && !s.error);
}

/** A bare automatic view has not been scanned yet. Marks or a result mean it has. */
export function awaitsDetection(s: Status) {
  return !!s.automatic && !s.track && !s.tracking && !s.area.length && !s.finish.length;
}

export function trackState(s: Status): TrackState {
  if (s.track?.state === "ready") return "recognized";
  return s.track?.state === "scanning" || awaitsDetection(s) ? "recognizing" : "missing";
}

export function setupHint(s: Status) {
  if (!s.area.length)
    return "Grid found. Mark the track area in the camera picture.";
  if (!s.finish.length)
    return "Check the outline, then find cars. A finish line is chosen automatically unless you mark one.";
  return "Check the marks, then find cars.";
}

export function emptyBoard(s: Status) {
  if (s.track || s.selected_only || identifyingCount(s)) return "";
  if (s.automatic) return s.tracking ? "Waiting for cars…" : confirmMarks;
  // A manual capture only records. The saved Run is tracked afterwards.
  return s.preview_id ? "Preview only. Start recording to save a run." : "";
}
