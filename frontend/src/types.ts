export type Point = [number, number];
export type BirdProjection = {
  planeKey: string;
  fit?: TileFitStats | null;
  gridOrigin: Point;
  maskOrigin?: Point;
  suggestedLimits?: Cal["drive_mask"];
  image: string;
  width: number;
  height: number;
  ppm: number;
  finish: Point[];
  aligned: number;
  total: number;
  reference: number;
  source: string;
  rectified: boolean;
  threshold: number;
  fixed?: boolean;
};
type TileFitStats = {
  rejected?: number[];
  points: number;
  used: number;
  rms_cm: number;
  flat_rms_cm: number;
  radial_rms_cm: number | null;
  k1: number | null;
  method: "grid" | "radial" | "board";
};
export type GridInspection = {
  reference: number;
  points: [number, number, number, number][];
  projected: Point[];
  error_cm: number[];
  lines: Point[][];
  fit: TileFitStats;
  rejected: number[];
};
export type Car = {
  id: number;
  name: string;
  bbox: [number, number, number, number];
};
export type Cal = {
  drive_mask?: { outer: Point[]; holes: Point[][] } | null;
  // Set once automatic limit detection ran, or the limits were saved or cleared.
  limits_checked?: boolean;
  tile_points?: [number, number, number, number][] | null;
  reference?: number;
  finish_reference?: number;
  use_grid?: boolean;
  points: Point[];
  width: number;
  height: number;
  finish: Point[];
};
export type Video = {
  source_start?: number;
  source_end?: number;
  timing?: Pick<Cal, "finish" | "finish_reference"> | null;
  grid?: Point | null;
  lens?: { rms: number; views: number; K: number[][]; D: number[] } | null;
  id: string;
  name: string;
  frames: number;
  fps: number;
  width: number;
  height: number;
  duration: number;
  tracked: boolean;
  camera?: { lens: string; equivalent_mm?: number } | null;
  calibration: Cal | null;
};
export type Sample = {
  bev?: Point | null;
  accel?: number | null;
  g_long?: number | null;
  g_lat?: number | null;
  g_total?: number | null;
  turn_rate_dps?: number | null;
  phase?: "accel" | "decel" | "steady" | null;
  frame: number;
  x: number;
  y: number;
  bbox: number[];
  state: string;
  observed: boolean;
  reidentified?: boolean;
  recovery?: {
    x: number;
    y: number;
    bbox: number[];
    score: number;
    world: Point | null;
  };
  world: Point | null;
  speed: number | null;
};
export type Lap = {
  lap_number: number;
  start_time?: number;
  end_time?: number;
  has_gaps?: boolean;
  estimated?: boolean;
  start_estimated?: boolean;
  end_estimated?: boolean;
  missing_frames?: number;
  start_frame: number;
  end_frame: number;
  lap_time: number;
};
export type ResultCar = Car & {
  samples: Sample[];
  laps: Lap[];
  stats: {
    best_lap_time?: number | null;
    best_lap_number?: number | null;
    best_lap_estimated?: boolean | null;
    top_speed: number | null;
    average_speed: number | null;
    measured_distance: number | null;
    observed_fraction: number;
  };
};
type LapStats = {
  best: number;
  average: number | null;
  best5: number | null;
  best3_run: number | null;
  consistency: number | null;
  clean: boolean[];
  laps: number;
};
export type LapTrace = {
  sectors: number[];
  time: number[];
  speed: number[];
  brakes: { before: number; min_speed: number; world: Point }[];
};
export type CarChrono = {
  stats: LapStats | null;
  top_speed: number | null;
  max_g: number | null;
  laps: Record<string, LapTrace>;
  ideal?: { time: number; sectors: { time: number; lap: number }[] };
};
export type Chrono = {
  cars: Record<string, CarChrono>;
  length?: number;
  sectors?: number[];
  distance?: number[];
  path?: Point[];
  corners?: { name: string; distance: number; start: number; world: Point }[];
};
export type Result = {
  video: { id: string };
  chrono?: Chrono;
  timing?: Pick<Cal, "finish" | "finish_reference"> | null;
  bird?: BirdProjection;
  bird_error?: string;
  engine?: string;
  corrected_frame?: number;
  recovery?: {
    model: string;
    attempted: number;
    accepted: number;
    confirmed?: number;
    device?: "cuda" | "cpu" | null;
    fallback?: boolean;
  };
  bidirectional?: { accepted: number; attempted: number };
  limits_applied?: boolean;
  association?: {
    high: number;
    low: number;
    reid?: { model: string; views: number[]; reidentified: number };
    appearance_status?: "active" | "short" | "fallback" | "unavailable" | "off";
    appearance_returns?: number;
  };
  cars: ResultCar[];
  start_frame: number;
  end_frame?: number;
  calibration: Cal | null;
};
export type Vehicle = { id: string; name: string; number: number | null };

export type Job = {
  id: string;
  tracks_version?: string;
  interrupted?: boolean;
  conflict?: "setup" | "tracks";
  video_id: string;
  status: string;
  progress: number;
  message: string;
};
export type VideoAsset = Pick<Video, "id" | "name">;
