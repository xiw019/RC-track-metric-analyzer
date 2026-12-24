import { useState, useRef, useEffect, useLayoutEffect } from "react";
import { requestConflict, type EditorSource, type SavedSetup } from "../library/recording";
import { scanAtFrame, selectionTarget, visibleScan, type Suggestion } from "./selection";
import type { Car, Result } from "../types";
import type { AnalysisControls } from "./engine";
import type { useAnalysisRange } from "./useAnalysisRange";
import type { Mode } from "../flow/navigation";

type Search = { frame: number; version: string; candidates: Suggestion[] };
type Pending = { kind: "find" | "pick"; controller: AbortController };

type Input = {
  source: EditorSource;
  setup: SavedSetup;
  invalidateSetup: () => void;
  frame: number;
  range: Pick<ReturnType<typeof useAnalysisRange>, "start" | "end" | "scanFrame">;
  cars: Car[];
  result: Result | null;
  editing: boolean;
  mode: Mode;
  playing: boolean;
  controls: AnalysisControls;
  blocked: boolean;
  drawing: boolean;
  seek: (frame: number) => void;
  feedback: { clear: () => void; fail: (message: string) => void };
};

export function useCarDetection(input: Input) {
  const { source, setup, cars, controls, feedback } = input;
  const { start, end, scanFrame } = input.range;
  const { editing, mode, playing, blocked, drawing } = input;
  const autoFound = useRef(false);
  const [search, setSearch] = useState<Search | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const locked = blocked || !!pending;
  const current = search?.version === setup.version ? search : null;
  const visible = visibleScan(current, input.frame, scanFrame, mode, playing, drawing);
  // A first automatic outline may arrive during a scan. A pick also depends on
  // the exact visible cards and the draft it would update.
  useLayoutEffect(() => pending ? () => pending.controller.abort() : undefined,
    [pending, source, setup.version]);
  const pick = pending?.kind === "pick" ? pending.controller : null;
  useLayoutEffect(() => pick ? () => pick.abort() : undefined, [pick, visible, cars, editing, blocked]);
  // Keep the detector's numbering in both the video and the picker.
  const available = visible?.candidates.map((s) => selectionTarget(cars, s.bbox) ? null : s) ?? [];
  function retainScanAt(frame: number) {
    setSearch((current) => scanAtFrame(current, frame));
  }
  const canFind = editing && mode === "select" && !playing && !drawing &&
    !locked && controls.canFind && scanFrame < end;
  async function run(kind: Pending["kind"], action: (signal: AbortSignal) => Promise<void>) {
    feedback.clear();
    const controller = new AbortController();
    setPending({ kind, controller });
    try {
      await action(controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (requestConflict(error) === "setup") input.invalidateSetup();
      else feedback.fail((error as Error).message);
    } finally {
      setPending((prior) => prior?.controller === controller ? null : prior);
    }
  }
  function findCars() {
    if (!canFind) return;
    autoFound.current = true;
    input.seek(scanFrame);
    setSearch(null);
    const params = new URLSearchParams({
      frame: String(scanFrame), start_frame: String(start), end_frame: String(end), device: controls.engine.device,
    });
    return run("find", async (signal) => {
      const candidates = await source.findCars(setup, params, signal);
      if (!signal.aborted) setSearch({ candidates, frame: scanFrame, version: setup.version });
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
    if (!canFind || autoFound.current || input.result || cars.length || search) return;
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
    },
    checkSuggestion,
    locked,
    cancelScan,
    retainScanAt,
    clearScan: () => setSearch(null),
  };
}
