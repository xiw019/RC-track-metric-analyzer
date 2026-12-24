import { savedBoxes, type DraftCar } from "../library/drafts.ts";
import type { EditorReport } from "../library/recording";
import type { effectiveEngine } from "./engine";

export type TrackingAction = "track" | "retry" | "recover";

type Setup = {
  analysis: ReturnType<typeof effectiveEngine>;
  learnAppearance: boolean;
  result: EditorReport | null;
  cars: DraftCar[];
  start: number;
  end: number;
  savedEnd: number;
  correcting: boolean;
};

export function canResume({
  correcting, result, cars, start, end, savedEnd,
}: Omit<Setup, "analysis" | "learnAppearance">) {
  if (!correcting || result?.cars.length !== 1 || cars.length !== 1) return false;
  const [car] = cars;
  return car.reportId === result.cars[0].id && car.id === car.reportId &&
    start > result.start_frame && start < end && end === savedEnd;
}

export function trackingRequest(action: TrackingAction, setup: Setup) {
  const { analysis, result } = setup;
  if (action === "recover") return { path: "/recover", body: analysis };

  const retry = action === "retry" ? result : null;
  const cars = savedBoxes(retry ?? setup);
  const frame = retry ? retry.start_frame : setup.start;
  const end = retry ? setup.savedEnd : setup.end;
  // Only a correction started in Replay may retain the existing prefix.
  const keep = action === "track" && canResume(setup);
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
