import { useState, useRef, useEffect } from "react";
import type { EditorSource } from "../library/recording";
import { scanAtFrame, selectionTarget, visibleScan, type Suggestion } from "./selection";
import type { Car, Result } from "../types";
import type { DeviceInfo } from "./engine";
import type { Mode } from "../flow/navigation";
type SearchResult = {
  candidates: Suggestion[];
  device: "cpu" | "cuda";
  fallback: boolean;
};

type Input = {
  source: EditorSource;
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
  const [search, setSearch] = useState<
    (SearchResult & { frame: number }) | null
  >(null);
  const [scan, setScan] = useState<AbortController | null>(null);
  const finding = !!scan;
  const locked = blocked || finding;
  useEffect(() => () => scan?.abort(), [scan]);
  const visible = visibleScan(search, frame, scanFrame, mode, playing, drawing);
  const suggestions = visible?.candidates ?? [];
  const matches = suggestions.map((s) => selectionTarget(cars, s.bbox));
  function retainScanAt(frame: number) {
    setSearch((current) => scanAtFrame(current, frame));
  }
  const canFind = editing && mode === "select" && !playing && !drawing &&
    !locked && !checking && !!device?.rf_detr && scanFrame < end;
  const findCars = async () => {
    if (!canFind) return;
    setError("");
    setNotice("");
    const target = scanFrame;
    seek(target);
    setSearch(null);
    const request = new AbortController();
    setScan(request);
    try {
      const params = new URLSearchParams({
        frame: String(target),
        start_frame: String(start),
        end_frame: String(end),
        device: engine,
      });
      const found = await source.request<SearchResult>("/find?" + params, {
        method: "POST",
        signal: request.signal,
      });
      if (!request.signal.aborted) setSearch({ ...found, frame: target });
    } catch (e) {
      if (!request.signal.aborted) setError((e as Error).message);
    } finally {
      setScan((current) => (current === request ? null : current));
    }
  };
  // Look for cars as soon as a new video reaches the Cars step.
  useEffect(() => {
    if (!canFind || autoFound.current || result || cars.length || search) return;
    autoFound.current = true;
    void findCars();
  }, [canFind]);

  function cancelScan(manual = false) {
    if (manual) autoFound.current = true;
    scan?.abort();
    setScan(null);
  }
  return {
    scanned: visible !== null,
    suggestions,
    matches,
    finding,
    canFind,
    findCars,
    locked,
    cancelScan,
    retainScanAt,
    clearScan: () => setSearch(null),
  };
}
