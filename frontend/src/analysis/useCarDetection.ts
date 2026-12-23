import { useState, useRef, useEffect } from "react";
import type { EditorSource } from "../library/recording";
import { selectionTarget, type Suggestion } from "./selection";
import type { Car, Result } from "../types";
import type { DeviceInfo } from "./engine";
import type { Mode } from "../replay/RacePlayer";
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
  ranged: boolean;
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
  setBoxTool: (value: null) => void;
  setError: (text: string) => void;
  setNotice: (text: string) => void;
};
export function useCarDetection({
  source,
  frame,
  start,
  end,
  ranged,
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
  setBoxTool,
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
  const scanned = !playing && mode === "select" && search?.frame === frame;
  const suggestions = scanned ? search.candidates : [];
  const matches = suggestions.map((s) =>
    frame === start ? selectionTarget(cars, s.bbox) : undefined,
  );
  const scanFrame = ranged || cars.length ? start : frame;
  const findCars = async () => {
    if (locked) return;
    setError("");
    setNotice("");
    setBoxTool(null);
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
    if (
      !editing ||
      mode !== "select" ||
      autoFound.current ||
      drawing ||
      result ||
      cars.length ||
      search
    )
      return;
    if (checking || !device?.rf_detr || locked || playing || scanFrame >= end)
      return;
    autoFound.current = true;
    void findCars();
  }, [editing, mode, device, locked, checking]);

  function cancelScan(manual = false) {
    if (manual) autoFound.current = true;
    scan?.abort();
    setScan(null);
  }
  return {
    scanned,
    suggestions,
    matches,
    scanFrame,
    finding,
    findCars,
    locked,
    cancelScan,
    setSearch,
  };
}
