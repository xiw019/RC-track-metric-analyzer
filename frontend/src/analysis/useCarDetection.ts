import { useState, useRef, useEffect, useLayoutEffect } from "react";
import { requestConflict, type EditorState, type ReportConflict, type SavedSetup } from "../library/recording";
import { scanAtFrame, selectionTarget, visibleScan, type Suggestion } from "./selection";
import type { useAnalysisDraft } from "./useAnalysisDraft";
import type { RecordingPlayback } from "../replay/useRecordingPlayback";
import type { AnalysisControls } from "./engine";
import type { Mode } from "../flow/navigation";

type Search = { frame: number; setup: SavedSetup; candidates: Suggestion[] };
type Pending = { kind: "find" | "pick"; controller: AbortController };

type Input = {
  editor: Pick<EditorState, "source" | "setup" | "result">;
  draft: Pick<ReturnType<typeof useAnalysisDraft>, "inputs" | "scanFrame" | "boxTool">;
  playback: Pick<RecordingPlayback, "frame" | "playing" | "seek">;
  invalidate: (issue: ReportConflict) => void;
  editing: boolean;
  mode: Mode;
  controls: AnalysisControls;
  blocked: boolean;
  feedback: { clear: () => void; fail: (message: string) => void };
};

export function useCarDetection({
  editor: { source, setup, result },
  draft: { inputs: { start, end, cars }, scanFrame, boxTool },
  playback: { frame, playing, seek },
  invalidate, editing, mode, controls, blocked, feedback,
}: Input) {
  const autoFound = useRef(false);
  const [search, setSearch] = useState<Search | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const locked = blocked || !!pending;
  const current = search?.setup === setup ? search : null;
  const visible = visibleScan(current, frame, scanFrame, mode, playing, !!boxTool);
  // A first automatic outline may arrive during a scan. A pick also depends on
  // the exact visible cards and the draft it would update.
  useLayoutEffect(() => pending ? () => pending.controller.abort() : undefined,
    [pending, source, setup]);
  const pick = pending?.kind === "pick" ? pending.controller : null;
  useLayoutEffect(() => pick ? () => pick.abort() : undefined, [pick, visible, cars, editing, blocked]);
  // Keep the detector's numbering in both the video and the picker.
  const available = visible?.candidates.map((s) => selectionTarget(cars, s.bbox) ? null : s) ?? [];
  function retainScanAt(frame: number) {
    setSearch((current) => scanAtFrame(current, frame));
  }
  const canFind = editing && mode === "select" && !playing && !boxTool &&
    !locked && controls.canFind && scanFrame < end;
  async function run(kind: Pending["kind"], action: (signal: AbortSignal) => Promise<void>) {
    feedback.clear();
    const controller = new AbortController();
    setPending({ kind, controller });
    try {
      await action(controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (requestConflict(error) === "setup") invalidate("setup");
      else feedback.fail((error as Error).message);
    } finally {
      setPending((prior) => prior?.controller === controller ? null : prior);
    }
  }
  function findCars() {
    if (!canFind) return;
    autoFound.current = true;
    seek(scanFrame);
    setSearch(null);
    const params = new URLSearchParams({
      frame: String(scanFrame), start_frame: String(start), end_frame: String(end), device: controls.engine.device,
    });
    return run("find", async (signal) => {
      const candidates = await source.findCars(setup, params, signal);
      if (!signal.aborted) setSearch({ candidates, frame: scanFrame, setup });
    });
  }
  function checkSuggestion(suggestion: Suggestion, accept: () => void) {
    if (locked || !available.includes(suggestion)) return;
    return run("pick", async (signal) => {
      await source.checkSetup(setup, signal);
      if (!signal.aborted) accept();
    });
  }
  // Look for cars as soon as a new video reaches the Cars step.
  useEffect(() => {
    if (!canFind || autoFound.current || result || cars.length || search) return;
    void findCars();
  }, [canFind]);

  function cancelScan(manual = false) {
    if (manual) autoFound.current = true;
    pending?.controller.abort();
    setPending(null);
  }
  return {
    picker: {
      available,
      found: visible?.candidates.length,
      finding: pending?.kind === "find",
      pending: !!pending,
      findCars: canFind ? findCars : undefined,
      missing: controls.finderMissing,
    },
    checkSuggestion,
    locked,
    cancelScan,
    retainScanAt,
    clearScan: () => setSearch(null),
  };
}
