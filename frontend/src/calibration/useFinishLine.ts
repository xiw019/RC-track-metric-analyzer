import { useState } from "react";
import type { Cal, BirdProjection, Result, Point } from "../types";
import type { useCalibration } from "./useCalibration";
import { api } from "../api";
import { floorLine } from "./finishLine";

type Input = {
  base: string;
  calibration: ReturnType<typeof useCalibration>;
  result: Result | null;
  busy: boolean;
  external: boolean;
  job: boolean;
  task: (fn: () => Promise<void>) => Promise<void>;
  switchMode: (mode: "finish") => void;
  setNotice: (message: string) => void;
  setError: (message: string) => void;
  setBusy: (value: boolean) => void;
  setLap: (value: undefined) => void;
  setResult: (r: Result) => void;
  openAnalysis: () => void;
};
export function useFinishLine({
  base,
  calibration,
  result,
  busy,
  external,
  job,
  task,
  switchMode,
  setNotice,
  setError,
  setBusy,
  setLap,
  setResult,
  openAnalysis,
}: Input) {
  const { calibrated, updated, commitCalibration } = calibration;
  const [finishView, setFinishView] = useState<BirdProjection | null>(null);
  function openFinish() {
    if (busy || external) return;
    if (!calibrated || updated) {
      switchMode("finish");
      if (calibrated && updated)
        setNotice(
          "Save or reset the current draft before using the overhead view.",
        );
      return;
    }
    void task(async () => {
      try {
        setFinishView(
          result?.bird ?? (await api<BirdProjection>(base + "/overhead")),
        );
      } catch {
        switchMode("finish");
        setNotice(
          "Overhead view unavailable. Mark the line on the camera image.",
        );
      }
    });
  }
  async function saveOverheadFinish(points: Point[]) {
    if (!finishView) return;
    setBusy(true);
    try {
      const value = await api<Cal>(base + "/calibration/finish", {
        method: "PUT",
        body: JSON.stringify(floorLine(finishView, points)),
      });
      commitCalibration(value);
      setLap(undefined);
      if (result) {
        try {
          setResult(await api<Result>(base + "/results"));
        } catch {
          setError(
            "Finish line saved. Reopen this recording to refresh lap times.",
          );
          return;
        }
      }
      if (result && !job) openAnalysis();
      setNotice(
        points.length
          ? result
            ? "Finish line saved. Lap times updated for all cars."
            : "Finish line saved."
          : "Finish line cleared.",
      );
    } finally {
      setBusy(false);
    }
  }
  return { finishView, setFinishView, openFinish, saveOverheadFinish };
}
