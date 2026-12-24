import { useCallback, useState } from "react";
import { clamp } from "./clamp";
import type { Lap, Result, Video } from "../types";
import { reviewFrame } from "../analysis/outcome";
import { traceFrame } from "./chrono";

// Telemetry and lap playback belong to the saved report. Pending car boxes
// can reuse the same numbers without changing what the driver is reviewing.
export function useRecordingPlayback(
  video: Video,
  result: Result | null,
  initialFrame: () => number,
  reviewing = true,
) {
  const [frame, setFrame] = useState(initialFrame);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.5);
  const [carId, setCarId] = useState<number>();
  const [lap, setLap] = useState<Lap>();
  const focus = result?.cars.find((car) => car.id === carId) ?? result?.cars[0];
  const selectedLap = reviewing && lap && focus?.laps.includes(lap) ? lap : undefined;

  // Keep memoized controls stable during playback, but let a replaced
  // report and its captured samples go even if the car number is unchanged.
  const focusId = focus?.id;
  const focusCar = useCallback((id: number) => {
    if (id === focusId) return;
    setLap(undefined);
    setCarId(id);
  }, [focusId, result]);

  const selectLap = useCallback((next?: Lap) => {
    setLap(next);
    if (next) setFrame(next.start_frame);
    setPlaying(!!next);
  }, [result]);

  const showLap = useCallback((car: number, next?: Lap) => {
    focusCar(car);
    selectLap(next);
  }, [focusCar, selectLap]);

  const inspectLap = useCallback((target: Lap, elapsed: number) => {
    setPlaying(false);
    setLap(target);
    setFrame(traceFrame(target, elapsed));
  }, [result]);

  function clearLap() {
    setLap(undefined);
  }
  function seek(n: number) {
    if (selectedLap && (n < selectedLap.start_frame || n > selectedLap.end_frame))
      clearLap();
    setPlaying(false);
    setFrame(clamp(n, 0, video.frames - 1));
  }
  function reviewCompleted(next: Result) {
    setCarId(undefined);
    clearLap();
    seek(next.corrected_frame ?? reviewFrame(next, video.fps));
  }

  return {
    frame, setFrame, playing, setPlaying, rate, setRate, seek, reviewCompleted,
    focus, focusCar, selectedLap, clearLap, selectLap, showLap, inspectLap,
  };
}

export type RecordingPlayback = ReturnType<typeof useRecordingPlayback>;
