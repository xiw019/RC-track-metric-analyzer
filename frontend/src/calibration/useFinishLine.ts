import { useState } from "react";
import type { BirdProjection, Result, Point } from "../types";
import { requestConflict } from "../library/recording";
import type { useCalibration } from "./useCalibration";
import { floorLine } from "./finishLine";

type Input = {
  calibration: ReturnType<typeof useCalibration>;
  result: Result | null;
  blocked: boolean;
  job: boolean;
  task: (fn: () => Promise<void>) => Promise<void>;
  switchMode: (mode: "finish") => void;
  notify: (message: string) => void;
  clearLap: () => void;
  openAnalysis: () => void;
};
export function useFinishLine(input: Input) {
  const { calibration, result, switchMode, notify } = input;
  const { editor, calibrated, updated, saveFinish } = calibration;
  const [finishView, setFinishView] = useState<BirdProjection | null>(null);
  function openFinish() {
    if (input.blocked) return;
    if (!calibrated || updated) {
      switchMode("finish");
      if (calibrated && updated)
        notify(
          "Save or reset the current draft before using the overhead view.",
        );
      return;
    }
    void input.task(async () => {
      try {
        setFinishView(result?.bird ?? (await editor.projection(calibration.setup, "/overhead")));
      } catch (error) {
        if (requestConflict(error) === "setup") throw error;
        switchMode("finish");
        notify(
          "Overhead view unavailable. Mark the line on the camera image.",
        );
      }
    });
  }
  async function saveOverheadFinish(points: Point[]) {
    if (!finishView) return;
    const { refreshed } = await saveFinish(floorLine(finishView, points));
    input.clearLap();
    if (result && !input.job) input.openAnalysis();
    if (result && !refreshed) return;
    if (!points.length) return notify("Finish line cleared.");
    notify(result ? "Finish line saved. Lap times updated for all cars." : "Finish line saved.");
  }
  return { finishView, setFinishView, openFinish, saveOverheadFinish };
}
