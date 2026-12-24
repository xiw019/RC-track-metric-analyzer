import { useState, useRef, useEffect, useLayoutEffect } from "react";
import { requestConflict, type EditorSource, type SavedSetup } from "../library/recording";
import { scanAtFrame, selectionTarget, visibleScan, type Suggestion } from "./selection";
import type { Car, Result } from "../types";
import type { DeviceInfo } from "./engine";
import type { Mode } from "../flow/navigation";

type Search = { frame: number; version: string; candidates: Suggestion[] };
type Pending = { kind: "find" | "pick"; controller: AbortController };

type Input = {
  source: EditorSource;
  setup: SavedSetup;
  invalidateSetup: () => void;
  frame: number;
  start: number;
  end: number;
  scanFrame: number;
  cars: Car[];
  result: Result | null;
  editing: boolean;
  mode: Mode;
  playing: boolean;
  checking: boolean;
  device: DeviceInfo | null;
  engine: string;
  blocked: boolean;
  drawing: boolean;
  seek: (frame: number) => void;
  setError: (text: string) => void;
  setNotice: (text: string) => void;
};
export function useCarDetection({
  source,
  setup,
  invalidateSetup,
  frame,
  start,
  end,
  scanFrame,
  cars,
  result,
  editing,
  mode,
  playing,
  checking,
  device,
  engine,
  blocked,
  drawing,
  seek,
  setError,
  setNotice,
}: Input) {
  const autoFound = useRef(false);
  const [search, setSearch] = useState<Search | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const locked = blocked || !!pending;
  const current = search?.version === setup.version ? search : null;
  const visible = visibleScan(current, frame, scanFrame, mode, playing, drawing);
  // A first automatic outline may arrive during a scan. A pick also depends on
  // the exact visible cards and the draft it would update.
  useLayoutEffect(() => () => pending?.controller.abort(), [pending, source, setup.version]);
  const pick = pending?.kind === "pick" ? pending.controller : null;
  useLayoutEffect(() => () => pick?.abort(), [pick, visible, cars, editing, blocked]);
  const suggestions = visible?.candidates ?? [];
  const matches = suggestions.map((s) => selectionTarget(cars, s.bbox));
  function retainScanAt(frame: number) {
    setSearch((current) => scanAtFrame(current, frame));
  }
  const canFind = editing && mode === "select" && !playing && !drawing &&
    !locked && !checking && !!device?.rf_detr && scanFrame < end;
  async function run(kind: Pending["kind"], action: (signal: AbortSignal) => Promise<void>) {
    setError("");
    setNotice("");
    const controller = new AbortController();
    setPending({ kind, controller });
    try {
      await action(controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (requestConflict(error) === "setup") invalidateSetup();
      else setError((error as Error).message);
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
      frame: String(scanFrame), start_frame: String(start), end_frame: String(end), device: engine,
    });
    return run("find", async (signal) => {
      const candidates = await source.findCars(setup, params, signal);
      if (!signal.aborted) setSearch({ candidates, frame: scanFrame, version: setup.version });
    });
  }
  function checkSuggestion(suggestion: Suggestion, accept: () => void) {
    if (locked || !suggestions.includes(suggestion)) return;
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
    scanned: visible !== null,
    suggestions,
    matches,
    finding: pending?.kind === "find",
    pending: !!pending,
    checkSuggestion,
    canFind,
    findCars,
    locked,
    cancelScan,
    retainScanAt,
    clearScan: () => setSearch(null),
  };
}
