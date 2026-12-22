import { savedBoxes } from "../library/drafts.ts";
import type { Car, Result } from "../types";
import type { EngineOptions } from "./engine";

export type TrackingAction = "track" | "retry" | "recover";

type Setup = {
  analysis: Omit<EngineOptions, "learn_appearance">;
  learnAppearance: boolean;
  result: Result | null;
  cars: Car[];
  start: number;
  end: number;
  savedEnd: number;
  resume: boolean;
};

export function trackingRequest(action: TrackingAction, setup: Setup) {
  const { analysis, result } = setup;
  if (action === "recover") return { path: "/recover", body: analysis };

  const retry = action === "retry" ? result : null;
  const cars = retry ? savedBoxes(retry) : setup.cars;
  const frame = retry ? retry.start_frame : setup.start;
  const end = retry ? setup.savedEnd : setup.end;
  // Only a correction started in Replay may retain the existing prefix.
  const keep = action === "track" && setup.resume && !!result;
  const body = {
    frame,
    end_frame: end,
    cars,
    ...analysis,
    learn_appearance: cars.length > 1 && setup.learnAppearance,
    keep_prefix: keep,
  };
  if (!result) return { path: "/track", body };
  const source = retry ? "the saved boxes" : "your selection";
  const count = cars.length + (cars.length === 1 ? " car" : " cars");
  const confirmation = keep
    ? `Resume from F${frame} through F${end}? This keeps earlier frames in the saved range.`
    : `Track ${count} from F${frame} through F${end} using ${source}? This replaces the saved tracks for this video. The video and calibration will stay intact.`;
  return { path: "/track", body, confirmation };
}
