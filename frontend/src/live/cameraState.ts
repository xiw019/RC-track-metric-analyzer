import type { Choice, Track } from "./LiveMetric";
export type Point = [number, number];
export type Box = [number, number, number, number];
export type Lap = { number: number; time: number; estimated: boolean };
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
  cars: LiveCar[];
  roster?: { id: number; name: string; count: number }[];
  unlinked_clips?: string[];
  tracking: boolean;
  behind: number;
  error: string;
  recordings: number;
};
export type Mode = "area" | "finish" | "cars";
export type CarPick = { id: number; name: string; bbox: Box };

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
export const seconds = (value?: number | null, digits = 3) =>
  value == null ? "—" : value.toFixed(digits);

export function pickCar(
  bbox: Box,
  roster: Status["roster"],
  picks: CarPick[],
  resume?: number,
): CarPick {
  const existing = roster?.find((car) => car.id === resume);
  if (existing) return { id: existing.id, name: existing.name, bbox };
  const used = new Set([...(roster ?? []), ...picks].map((car) => car.id));
  for (let id = 1; id <= 99; id++) {
    if (!used.has(id)) return { id, name: "Car " + id, bbox };
  }
  // At the server ID limit, require an explicit choice of an existing car.
  return { id: 0, name: "", bbox };
}

const hints = {
  area: "Click around the outside of the track, then choose Save area.",
  finish: "Click both ends of the finish line.",
  cars: "Click each car to time, or drag a box around it.",
};
const confirmMarks = "Confirm the track area and finish line before starting.";

export function cameraHint(s: Status, mode?: Mode) {
  if (mode) return hints[mode];
  if (s.track || s.selected_only || (s.run_id && s.tracking)) return "";
  if (s.preview_id) return "Preview only. Start recording to save a run.";
  if (s.state === "live" && !s.finish.length)
    return "Mark the track area and the finish line first.";
  if (s.automatic)
    return s.tracking ? "Automatic timing saves as you drive." : confirmMarks;
  if (s.state === "live" && !s.tracking)
    return "Let the cars drive a lap, then choose Select cars.";
  return "";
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

export function setupHint(s: Status) {
  if (!s.area.length)
    return "Grid found. Mark the track area in the camera picture.";
  if (!s.finish.length)
    return "Check the outline and mark the finish line in the camera picture.";
  if (s.preview_id) return "Start recording when ready.";
  return s.automatic
    ? "Check the marks, then find cars."
    : "Select cars to start timing.";
}

export function emptyBoard(s: Status) {
  if (s.track || s.selected_only || identifyingCount(s)) return "";
  if (s.automatic) return s.tracking ? "Waiting for cars…" : confirmMarks;
  if (s.preview_id)
    return "You can check the camera angle and mark the track without recording.";
  return "Lap times appear here once cars are selected.";
}

export function dragBox([x, y]: Point, [endX, endY]: Point): Box {
  return [
    Math.min(x, endX),
    Math.min(y, endY),
    Math.abs(endX - x),
    Math.abs(endY - y),
  ];
}

export function selectedBox(start: Point, end: Point, found: Box[]) {
  const box = dragBox(start, end);
  if (box[2] >= 6 && box[3] >= 6) return box;
  let nearest: Box | undefined;
  let distance = Infinity;
  for (const candidate of found) {
    const [x, y, w, h] = candidate;
    const d = Math.hypot(x + w / 2 - end[0], y + h / 2 - end[1]);
    if (d >= distance) continue;
    distance = d;
    nearest = candidate;
  }
  if (nearest && distance < Math.max(30, nearest[2], nearest[3]))
    return nearest;
}
