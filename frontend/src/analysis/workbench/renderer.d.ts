import type { Clock } from "../TrackMetrics";
import type { Lap, ReportState } from "./report";

export function createRenderer(root: ShadowRoot, state: ReportState, env?: typeof globalThis): {
  state: ReportState;
  cols: string[];
  G: string;
  W: string;
  A: string;
  co(slot: number): string;
  tone(value: number): string;
  speed(value: number | null | undefined): number | null;
  selectedLap(slot: number): Lap;
  lapIndexAt(car: number): number;
  vf(slot: number): number;
  byTime(t: number): number;
  selectedChannels(): number[];
  updateColors(): void;
  videos: HTMLVideoElement[];
  image: HTMLImageElement;
  /** The car identity in the Run metrics. */
  carId(car: { id: number }): string;
  clock: Clock;
  paint(): void;
  halt(): void;
  play(): void;
  step(direction: number): void;
  seek(position: number): void;
  part(index: number): void;
  turn(index: number): void;
  dispose(): void;
};
