import type { ReportOwner } from "../library/recording";
import type { CircuitView } from "../replay/circuit";
import type { Braking, Point as Pixel } from "../types";

// The Run metrics contract in docs/Architecture.md. A null value cannot be measured.
export type Summary = {
  laps: number;
  last: number | null;
  best: number | null;
  average: number | null;
  consistency: number | null;
  ideal: number | null;
  peak_speed: number | null;
  average_speed: number | null;
  distance: number | null;
  peak_g: number | null;
  observed: number | null;
};
type Car = Summary & {
  id: string;
  label: string | null;
  review: boolean;
  on_track: boolean | null;
  vehicle_id: string;
  vehicle: number | null;
};
export type VehicleSummary = Summary & { vehicle_id: string; cars: string[] };
export type Lap = {
  id: string;
  car: string;
  number: number;
  /** Null when the car was lost too long to count the laps in this span. */
  duration: number | null;
  start: number;
  estimated: boolean;
  missed: number | null;
  sectors: number[] | null;
};
export type Metrics = {
  session_id: string;
  run_id: string;
  source: ReportOwner["linkId"];
  open: boolean;
  finish: { placed: boolean; default: boolean };
  lap_length: number | null;
  cars: Car[];
  vehicles: VehicleSummary[];
  laps: Lap[];
};
/** One live reading. A recording reads the loaded sample at the playhead. */
export type Now = {
  car: string;
  lap: number | null;
  elapsed: number | null;
  speed?: number | null;
  accel?: number | null;
  g_long?: number | null;
  g_lat?: number | null;
  g_total?: number | null;
};
export type Point = [time: number, speed: number | null, x: number, y: number, first: boolean];
export type Trace = {
  points: Point[];
  view?: string;
  width?: number;
  height?: number;
  area?: number[][];
  finish?: number[][];
  /** The overhead picture under the paths. */
  image?: string | null;
  circuit?: (CircuitView & { outer: Pixel[] }) | null;
  aligned?: Aligned | null;
};
/** 201 readings at equal distances along the reference lap of the view. */
export type Aligned = {
  length: number;
  corners: { name: string; distance: number; at: Pixel | null }[];
  time: number[];
  braking?: Braking[];
  channels: Record<"speed" | "acceleration" | "lateral" | "longitudinal", (number | null)[]>;
};

/** The braking zones of two laps that overlap on the track. A zone of only one lap has no partner. */
export function brakingPairs(focus: Braking[], reference: Braking[]) {
  const left = new Set(reference);
  return focus.map((zone) => {
    const shared = (other: Braking) => Math.min(zone.end, other.end) - Math.max(zone.start, other.start);
    const partner = [...left].reduce<Braking | undefined>(
      (best, other) => shared(other) > (best ? shared(best) : 0) ? other : best, undefined);
    if (partner) left.delete(partner);
    return { zone, reference: partner };
  });
}

/** The fastest split of each sector, and the lap that set it. */
export function idealSectors(laps: RunLap[]) {
  const timed = laps.filter((lap) => lap.sectors);
  if (!timed.length) return;
  const best = timed.reduce((a, b) => (b.duration < a.duration ? b : a));
  return {
    best,
    sectors: [0, 1, 2].map((k) => {
      const from = timed.reduce((a, b) => (b.sectors![k] < a.sectors![k] ? b : a));
      return { own: best.sectors![k], time: from.sectors![k], from };
    }),
  };
}

// Numbers are anonymous Session cars. Strings are user names or recording aliases.
type CarLabel = string | number | undefined;
/** ordinal counts the laps of a vehicle across its Stints or recorded tracks. */
type Counted<T> = Lap & { duration: T; label: CarLabel; ordinal: number };
export type RunLap = Counted<number>;
export type Row = VehicleSummary & { label: CarLabel; flags: string[]; runLaps: RunLap[]; incomplete: Counted<null>[] };

/** Put each lap under its vehicle. Every value stays as the server sent it. */
export function vehicleRows({ cars, vehicles, laps, source, open }: Metrics): Row[] {
  const byCar = new Map<string, Lap[]>(cars.map((car) => [car.id, []]));
  for (const lap of laps) byCar.get(lap.car)?.push(lap);
  const known = new Map(cars.map((car) => [car.id, car]));
  return vehicles.map((vehicle) => {
    const members = vehicle.cars.map((id) => known.get(id)!);
    const label = members[0].label || (members[0].vehicle ?? undefined);
    const flags = [];
    if (open && !members.some((car) => car.on_track)) flags.push("Off track");
    if (source === "live" && members.some((car) => car.review)) flags.push("Check identity");
    const runLaps: RunLap[] = [], incomplete: Row["incomplete"] = [];
    vehicle.cars.flatMap((id) => byCar.get(id)!).sort((a, b) => a.start - b.start).forEach(({ duration, ...lap }, i) => {
      const counted = { ...lap, label, ordinal: i + 1 };
      if (duration == null) incomplete.push({ ...counted, duration });
      else runLaps.push({ ...counted, duration });
    });
    return { ...vehicle, label, flags, runLaps, incomplete };
  });
}
