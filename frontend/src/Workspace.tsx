import { useTrackingJob } from "./analysis/useTrackingJob";

import { recordingSession } from "./analysis/workbench/session";
import { tr } from "./locale/Language";
import { FloorGrid, useVerifiedGrid } from "./calibration/VerifiedGrid";
import CalibrationStatus from "./calibration/CalibrationStatus";
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useState,
  useRef,
} from "react";
import {
  RotateCcw,
  Pentagon,
  Check,
  LoaderCircle,
  X,
  MousePointerSquareDashed,
  Monitor,
  Play,
  CheckCircle2,
  ChevronRight,
  AlertCircle,
  Map as TrackMap,
} from "lucide-react";
import { api } from "./api";
import { captureDraft, savedBoxes, type Draft } from "./library/drafts";
import type {
  Video,
  Cal,
  Result,
  Job,
  Car,
  Point,
  Library,
  GridInspection,
} from "./types";
import RacePlayer, { type Mode } from "./replay/RacePlayer";
import { stamp } from "./analysis/AnalysisRange";
import {
  maxCars,
  placeCar,
  selectionTarget,
  type Suggestion,
} from "./analysis/selection";
import type { DeviceInfo } from "./analysis/EnginePanel";
import { enginePreferences, saveEnginePreferences } from "./analysis/engine";
import DriveMask, { LimitsOutline } from "./calibration/DriveMask";
const OverheadFinish = lazy(() => import("./calibration/OverheadFinish"));
import { floorLine } from "./calibration/finishLine";
import type { BirdProjection } from "./types";
import { GridShortcut } from "./calibration/AutoTiles";
import { useTrackGrid } from "./calibration/useTrackGrid";
const GridInspector = lazy(() => import("./calibration/GridInspector"));
import MonitorPanel from "./replay/MonitorPanel";
const CarNameDialog = lazy(() => import("./analysis/CarNameDialog"));
import CarRecords from "./replay/CarRecords";
import type { Lap } from "./types";

import { SessionGuide, useGuide } from "./guide/QuickGuide";
import Settings, { type TrackSettings } from "./flow/Settings";
import { usePreferences } from "./flow/preferences";
import {
  CarPicker,
  FinishWhileTracking,
  FlowHead,
  TrackFromAbove,
} from "./flow/Flow";
import { TimingActions } from "./replay/TimingActions";
import { traceFrame } from "./replay/chrono";

import { recordingCal, type Session } from "./library/recording";
import CalibrationPanel from "./calibration/CalibrationPanel";
const ReviewDetails = lazy(() => import("./replay/ReviewDetails"));
const AnalysisDesk = lazy(() => import("./analysis/workbench/AnalysisDesk"));
type SearchResult = {
  candidates: Suggestion[];
  device: "cpu" | "cuda";
  fallback: boolean;
};
// Open on a real observation, never a prediction. Prefer the first stable
// stretch and fall back to the longest one if the clip is very short.
function reviewFrame(result: Result, fps: number) {
  const samples = result.cars[0]?.samples ?? [];
  let best = result.start_frame,
    longest = 0;
  const minimum = Math.max(2, Math.ceil(fps / 4));
  for (let i = 0; i < samples.length;) {
    if (!samples[i].observed) {
      i++;
      continue;
    }
    const first = i++;
    while (
      i < samples.length &&
      samples[i].observed &&
      samples[i].frame === samples[i - 1].frame + 1
    )
      i++;
    const n = i - first;
    if (n > longest) {
      longest = n;
      best = samples[first + Math.floor(n / 2)].frame;
      if (n >= minimum) break;
    }
  }
  if (samples.some((s) => s.frame === best && s.g_total != null)) return best;
  return samples.find((s) => s.g_total != null)?.frame ?? best;
}
const confirmAction = (message: string) => window.confirm(tr(message));

export default function Workspace({
  showShelf,
  library,
  openRecording,
  initial,
  guide,
  drafts,
  device,
  probeError,
  onLock,
  onTracked,
  external,
  settingsOpen,
  closeSettings,
}: {
  initial: Session;
  showShelf: (current?: Video) => void;
  library: Library;
  openRecording: (id: string) => void;
  guide: ReturnType<typeof useGuide>;
  drafts: Map<string, Draft>;
  device: DeviceInfo | null;
  probeError: string;
  onLock: (busy: boolean) => void;
  onTracked: (id: string) => void;
  external: boolean;
  settingsOpen: boolean;
  closeSettings: () => void;
}) {
  const prefs = usePreferences();
  const [adjusting, setAdjusting] = useState(false);
  const [trackBird, setTrackBird] = useState<BirdProjection | null>(null);
  const [mapFailed, setMapFailed] = useState(false);
  const autoMapped = useRef(false);
  const rescan = useRef(false);
  const autoFound = useRef(false);
  const [v, setVideo] = useState(initial.video);
  const { draft } = initial;
  const [inspection, setInspection] = useState<GridInspection | null>(null);
  const base = "/videos/" + v.id;
  const [tiles, setTiles] = useState(
    () =>
      draft?.tiles ??
      (!v.calibration ||
        [v.calibration.width, v.calibration.height].every((n) =>
          Number.isInteger(n * 2),
        )),
  );
  const [job, setJob] = useState(initial.job),
    [result, setResult] = useState(initial.result);
  const [surface, setSurface] = useState<"editor" | "library" | "analysis">(
    initial.job || initial.fresh ? "editor" : "analysis",
  );
  const editing = surface === "editor";

  function openAnalysis(target: "analysis" | "library" = "analysis") {
    scan?.abort();
    setScan(null);
    setBoxTool(null);
    setPlaying(false);
    setSurface(target);
  }
  const [mode, setMode] = useState<Mode>(
    draft?.mode ??
      (result ? "review" : v.calibration?.points.length ? "select" : "scale"),
  );
  const calibrationReturn = useRef<"select" | "review">(
    draft?.returnTo ?? (result ? "review" : "select"),
  );
  const [frame, setFrame] = useState(
    () => draft?.frame ?? (result ? reviewFrame(result, v.fps) : 0),
  );
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.5);
  const [cars, setCars] = useState<Car[]>(
    () => draft?.cars ?? (result ? savedBoxes(result) : []),
  );
  const [start, setStart] = useState(draft?.start ?? result?.start_frame ?? 0),
    [end, setEnd] = useState(draft?.end ?? result?.end_frame ?? v.frames - 1),
    [correcting, setCorrecting] = useState(draft?.correcting ?? false),
    [active, setActive] = useState(draft?.active ?? cars[0]?.id ?? 0);
  const savedEnd = result?.end_frame ?? v.frames - 1;
  const ranged = start > 0 || end < v.frames - 1;
  const awayFromStart = frame !== start && (ranged || cars.length > 0);
  const resume =
    correcting &&
    cars.length === 1 &&
    end === savedEnd &&
    start > (result?.start_frame ?? 0);
  const [saved, setSaved] = useState(() => recordingCal(v)),
    [cal, setCal] = useState(draft?.cal ?? saved);
  const mapping = editing && mode === "scale" && !job && !external;
  const trackGrid = useTrackGrid(v, cal, tiles, start, !mapping);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  useEffect(() => {
    const next = captureDraft(v, result, saved, {
      start,
      end,
      cars,
      active,
      correcting,
      tiles,
      cal,
      mode,
      returnTo: calibrationReturn.current,
    });
    if (next) drafts.set(v.id, next);
    else drafts.delete(v.id);
  }, [
    drafts,
    v,
    result,
    saved,
    start,
    end,
    cars,
    active,
    correcting,
    tiles,
    cal,
    mode,
  ]);
  const [search, setSearch] = useState<
    (SearchResult & { frame: number }) | null
  >(null);
  const [scan, setScan] = useState<AbortController | null>(null);
  const finding = !!scan;
  useEffect(() => () => scan?.abort(), [scan]);
  const scanned = !playing && mode === "select" && search?.frame === frame;
  const suggestions = scanned ? search.candidates : [];
  const matches = suggestions.map((s) =>
    frame === start ? selectionTarget(cars, s.bbox) : undefined,
  );
  const scanFrame = ranged || cars.length ? start : frame;
  const [boxTool, setBoxTool] = useState<{ frame: number; id?: number } | null>(
    null,
  );
  const redraw = cars.find((c) => c.id === boxTool?.id);
  const [limitsView, setLimitsView] = useState<BirdProjection | null>(null);
  const [finishView, setFinishView] = useState<BirdProjection | null>(null);
  const sessionData = useMemo(() => {
    if (editing || finishView) return null;
    return recordingSession(v, result);
  }, [editing, finishView, v, result]);
  const [options, setOptions] = useState(enginePreferences);
  const checking = !device && !probeError;
  const analysis = {
    bidirectional: options.bidirectional,
    device:
      options.device === "cuda" && !device?.cuda_available
        ? "auto"
        : options.device,
    rf_detr: options.rf_detr && !!device?.rf_detr,
  };
  const canScan = !checking && (analysis.rf_detr || analysis.bidirectional);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(
    draft ? "Restored your setup from this session." : "",
  );
  const locked = !!job || busy || finding || external;
  useEffect(() => {
    if (!boxTool) return;
    if (mode !== "select" || playing || locked || frame !== boxTool.frame) {
      setBoxTool(null);
      return;
    }
    const cancel = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        setBoxTool(null);
        setError("");
      }
    };
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [boxTool, mode, frame, playing, locked]);
  const focus = result?.cars.find((c) => c.id === active) ?? result?.cars[0];
  const [lap, setLap] = useState<Lap | undefined>(undefined);
  const selectedLap =
    mode === "review" && lap && focus?.laps.includes(lap) ? lap : undefined;
  const focusCar = useCallback(
    (id: number) => {
      if (id === focus?.id) return;
      setLap(undefined);
      setActive(id);
    },
    [focus?.id],
  );
  const selectLap = useCallback((next?: Lap) => {
    setLap(next);
    if (next) {
      setFrame(next.start_frame);
      setPlaying(true);
    } else {
      setPlaying(false);
    }
  }, []);
  const selectedCar = cars.find((c) => c.id === active);
  const [renaming, setRenaming] = useState(false);
  const nameTarget = mode === "review" ? focus : selectedCar;
  const original = result?.cars.find((c) => c.id === nameTarget?.id);
  // A new interval may reuse the same slot for a completely different car.
  const sameSelection =
    !!original &&
    cars.some(
      (c) =>
        c.id === original.id &&
        (correcting ||
          (start === result?.start_frame &&
            c.bbox.every((v, i) => v === original.bbox[i]))),
    );
  const savedName = mode === "review" || sameSelection;
  function openName() {
    setPlaying(false);
    setRenaming(true);
  }
  async function saveName(name: string) {
    if (!nameTarget) return;
    const id = nameTarget.id;
    if (savedName && result) {
      await api(base + "/cars/" + id, {
        method: "PATCH",
        body: JSON.stringify({ name }),
      });
      setResult({
        ...result,
        cars: result.cars.map((c) => (c.id === id ? { ...c, name } : c)),
      });
    }
    if (mode === "select" || sameSelection)
      setCars((current) =>
        current.map((c) => (c.id === id ? { ...c, name } : c)),
      );
  }
  const seek = (n: number) => {
    if (
      selectedLap &&
      (n < selectedLap.start_frame || n > selectedLap.end_frame)
    )
      setLap(undefined);
    setPlaying(false);
    setFrame(Math.max(0, Math.min(v.frames - 1, n)));
  };
  useEffect(() => {
    if (!notice) return;
    const tid = setTimeout(() => setNotice(""), 4700);
    return () => clearTimeout(tid);
  }, [notice]);
  useEffect(() => {
    if (external || guide.open) setPlaying(false);
  }, [external, guide.open]);
  useEffect(() => {
    onLock(!!job || busy || finding);
  }, [job, busy, finding]);
  useTrackingJob(job?.id, base, {
    progress: setJob,
    failed: setError,
    cancelled: () => setNotice("Canceled. Previous results were kept."),
    complete(res) {
      setResult(res);
      onTracked(v.id);
      openAnalysis();
      setMode("review");
      setActive(res.cars[0]?.id ?? 0);
      setCars(savedBoxes(res));
      setStart(res.start_frame);
      setEnd(res.end_frame ?? v.frames - 1);
      setCorrecting(false);
      setSearch(null);
      setLap(undefined);
      const hits = res.recovery;
      setNotice(
        [
          "Tracking complete.",
          res.association?.reid &&
            `ReID matches · ${res.association.reid.reidentified}`,
          hits?.device &&
            `RF-DETR · ${hits.device === "cuda" ? "GPU" : hits.fallback ? "CPU fallback" : "CPU"} · ${hits.confirmed ?? 0} confirmed`,
          res.bidirectional &&
            `Bidirectional · ${res.bidirectional.accepted} recovered`,
        ]
          .filter(Boolean)
          .join("  /  "),
      );
      seek(res.corrected_frame ?? reviewFrame(res, v.fps));
    },
  });
  const task = async (fn: () => Promise<void>) => {
    setError("");
    setBusy(true);
    setNotice("");
    setPlaying(false);
    try {
      await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  function switchMode(next: Mode) {
    if (
      (next === "scale" || next === "finish") &&
      (mode === "select" || mode === "review")
    )
      calibrationReturn.current = mode;
    if (next !== "review") setLap(undefined);
    setError("");
    setNotice("");
    setPlaying(false);
    setMode(next);
    if (next === "scale" && previewGrid) seek(previewGrid.reference);
    else if (next === "scale" && cal.points.length) seek(cal.reference ?? 0);
    if (next === "finish" && cal.finish.length) seek(cal.finish_reference ?? 0);
    if (next === "select") {
      if (cars.length || ranged) seek(start);
      setActive(cars.find((c) => c.id === active)?.id ?? cars[0]?.id ?? 0);
    }
    if (next === "review") {
      openAnalysis();
      setActive(focus?.id ?? 0);
      if (result && (frame < result.start_frame || frame > savedEnd))
        seek(result.start_frame);
    }
  }
  function openGridSetup() {
    switchMode("scale");
    if (previewGrid && cal.finish.length !== 1) trackGrid.review();
    else if (trackGrid.state.kind === "searching") trackGrid.manual();
  }
  function changeRange(first: number, last: number, seekTo: number) {
    if (locked || first < 0 || first >= last || last >= v.frames) return;
    if (first !== start && cars.length) {
      if (
        !confirmAction(
          "Moving the start clears the current car boxes. Select cars again on the new start frame? Saved results will stay intact.",
        )
      )
        return;
      setCars([]);
      setActive(0);
    }
    setError("");
    setNotice("");
    setBoxTool(null);
    if (first !== start || last !== end) {
      setSearch(null);
      setCorrecting(false);
    }
    setStart(first);
    setEnd(last);
    seek(seekTo);
  }
  function drawCar(id?: number) {
    if (job || busy || external) return;
    // The worker may finish its current scan. Ignore its answer once the
    // driver has switched to manual selection.
    autoFound.current = true;
    scan?.abort();
    setScan(null);
    setError("");
    setNotice("");
    seek(scanFrame);
    if (id !== undefined) setActive(id);
    setBoxTool({ frame: scanFrame, id });
    replayPane.current
      ?.querySelector(".rp-view")
      ?.scrollIntoView({ block: "nearest" });
  }
  function click([x, y]: Point) {
    if (autoScale) return;
    setError("");
    setNotice("");
    if (mode === "scale" || mode === "finish") {
      const key = mode === "scale" ? "points" : "finish",
        items = cal[key];
      const next: Point[] = [
        ...(items.length === (mode === "scale" ? 4 : 2) ? [] : items),
        [x, y],
      ];
      const refKey = mode === "scale" ? "reference" : "finish_reference";
      if (next.length > 1 && frame !== (cal[refKey] ?? 0)) {
        seek(cal[refKey] ?? 0);
        setNotice(
          "Back on the first calibration frame. Mark the remaining points here.",
        );
        return;
      }
      setCal({
        ...cal,
        [key]: next,
        [refKey]: frame,
        ...(mode === "scale" ? { use_grid: false, tile_points: null } : {}),
      });
      return;
    }
    const contains = ({ bbox: [a, b, w, h] }: Pick<Car, "bbox">) =>
      x >= a && x <= a + w && y >= b && y <= b + h;
    const selected = frame === start && cars.find(contains);
    if (selected && !redraw) {
      setActive(selected.id);
      setBoxTool(null);
      return;
    }
    const match = !boxTool && suggestions.find(contains);
    if (match) return pickSuggestion(match);
    place(x, y);
  }
  function pickSuggestion(suggestion: Suggestion) {
    place(suggestion.x, suggestion.y, suggestion.bbox, true);
  }
  function place(x: number, y: number, box?: Car["bbox"], detected = false) {
    if (mode !== "select" || locked || playing) return;
    setError("");
    setNotice("");
    if (frame >= end) {
      setError(
        "Choose a frame before the end of the range or extend the range.",
      );
      return;
    }
    if (
      start !== frame &&
      (cars.length > 0 || ranged) &&
      !confirmAction(
        cars.length
          ? "Changing the start frame clears your selection. Select cars on this frame instead?"
          : "Move the start of the analysis range to this frame and select a car here?",
      )
    )
      return;

    const existing = start === frame ? cars : [];
    const picked = !detected && start === frame ? redraw : undefined;
    const prior =
      correcting && start === frame && !existing.length
        ? result?.cars[0]
        : undefined;
    const w = Math.min(picked?.bbox[2] ?? 40, v.width),
      h = Math.min(picked?.bbox[3] ?? 28, v.height);
    const bbox: Car["bbox"] = box ?? [
      Math.max(0, Math.min(x - w / 2, v.width - w)),
      Math.max(0, Math.min(y - h / 2, v.height - h)),
      w,
      h,
    ];
    const next = placeCar(existing, bbox, picked?.id, prior);
    if (!next.cars) return setError(next.error);
    setBoxTool(null);
    setCars(next.cars);
    if (start !== frame) setCorrecting(false);
    setStart(frame);
    setActive(next.active);
  }
  function reselect() {
    if (!result || locked || frame >= savedEnd) return;
    const edited =
      cars.length &&
      (start !== result.start_frame ||
        end !== savedEnd ||
        JSON.stringify(cars) !== JSON.stringify(savedBoxes(result)));
    if (
      edited &&
      !confirmAction(
        "Discard pending selections and reselect the car on this frame? Saved tracks will stay intact.",
      )
    )
      return;
    setPlaying(false);
    setError("");
    setNotice("");
    setStart(frame);
    setEnd(savedEnd);
    setCorrecting(result.cars.length === 1);
    setSearch(null);
    setCars([]);
    setActive(0);
    setMode("select");
  }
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
        device: analysis.device,
      });
      const found = await api<SearchResult>(base + "/find?" + params, {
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
  const startJob = (action: "track" | "retry" | "recover") =>
    task(async () => {
      const gaps = action === "recover";
      const retry = action === "retry" && result;
      const selected = retry ? savedBoxes(retry) : cars;
      const first = retry ? retry.start_frame : start;
      const last = retry ? savedEnd : end;
      // Only an explicit correction from Replay may prepend existing samples.
      const keep = action === "track" && resume;
      if (
        !gaps &&
        result &&
        !confirmAction(
          keep
            ? `Resume from F${first} through F${last}? This keeps earlier frames in the saved range.`
            : `Track ${selected.length} ${selected.length === 1 ? "car" : "cars"} from F${first} through F${last} using ${retry ? "the saved boxes" : "your selection"}? This replaces the saved tracks for this video. The video and calibration will stay intact.`,
        )
      )
        return;
      setJob(
        await api<Job>(base + (gaps ? "/recover" : "/track"), {
          method: "POST",
          body: gaps
            ? JSON.stringify(analysis)
            : JSON.stringify({
                frame: first,
                end_frame: last,
                cars: selected,
                ...analysis,
                learn_appearance:
                  selected.length > 1 && options.learn_appearance,
                keep_prefix: keep,
              }),
        }),
      );
    });
  const storeCalibration = (candidate: Cal) =>
    api<Cal>(
      base + "/calibration" + (saved.points.length ? "" : "?auto_limits=true"),
      {
        method: "PUT",
        body: JSON.stringify(candidate),
      },
    );
  const mappingNotice = (value: Cal) =>
    value.drive_mask?.outer.length
      ? "Track mapped. Check the outline in Track limits."
      : "Track mapped without limits. Draw a boundary in Track limits if needed.";
  const applyCalibration = async (candidate: Cal, stay = false) => {
    const value = await storeCalibration(candidate);
    setSaved(value);
    setCal(value);
    trackGrid.manual();
    setSearch(null);
    if (result) {
      const refreshed = await api<Result>(base + "/results");
      setResult(refreshed);
      if (
        !refreshed.cars
          .find((c) => c.id === active)
          ?.samples.some((s) => s.frame === frame && s.g_total != null)
      )
        seek(reviewFrame(refreshed, v.fps));
    }
    setAdjusting(false);
    if (!stay) switchMode(calibrationReturn.current);
    setNotice(
      saved.points.length ? "Calibration saved." : mappingNotice(value),
    );
  };
  const lineOnly =
    mode === "finish" && !saved.points.length && !cal.points.length;
  const save = () =>
    task(async () => {
      if (!lineOnly) return applyCalibration(cal);
      const { finish, finish_reference } = cal;
      const timing = await api<NonNullable<Video["timing"]>>(base + "/timing", {
        method: "PUT",
        body: JSON.stringify({ finish, finish_reference }),
      });
      const value = { ...saved, ...timing };
      setSaved(value);
      setCal(value);
      if (result) setResult(await api<Result>(base + "/results"));
      switchMode(calibrationReturn.current);
      setNotice(finish.length ? "Finish line saved." : "Finish line cleared.");
    });
  const inspect = (candidate: Cal) =>
    task(async () => {
      setInspection(
        await api<GridInspection>(base + "/calibration/inspect", {
          method: "POST",
          body: JSON.stringify(candidate),
        }),
      );
    });
  const applyTiles = async (candidate: Cal) => {
    setPlaying(false);
    setBusy(true);
    try {
      await applyCalibration(candidate);
      setTiles(true);
    } finally {
      setBusy(false);
    }
  };
  const steps: [Mode, string][] = [
    ["scale", "Track"],
    ["select", "Cars"],
    ["review", "Analysis report"],
  ];
  const calibrated = !!saved.points.length;
  const stepDone: Record<Mode, boolean> = {
    scale: calibrated || saved.finish.length === 2,
    finish: calibrated || saved.finish.length === 2,
    select: !!result,
    review: false,
  };
  const fit = result?.bird?.fit;
  const fitMode =
    fit?.method === "radial"
      ? "Grid + radial correction"
      : fit?.method === "board"
        ? "Grid + checkerboard"
        : "Tile grid";
  const reloadLens = async () => {
    const fresh = await api<Video>(base);
    setVideo(fresh);
    trackGrid.manual();
    setSearch(null);
    setSaved(recordingCal(fresh));
    setCal((old) => ({ ...old, drive_mask: null }));
    if (result) setResult(await api<Result>(base + "/results"));
  };
  const openLimits = () =>
    task(async () => {
      setLimitsView(await api<BirdProjection>(base + "/limits?detect=true"));
    });
  const updated = useMemo(
    () => JSON.stringify(cal) !== JSON.stringify(saved),
    [cal, saved],
  );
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
      setSaved(value);
      setCal(value);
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
  // Map the track as soon as the floor tiles are found, so the driver sees it happen.
  const proposal =
    trackGrid.state.kind === "ready" ? trackGrid.edits?.cal : undefined;
  useEffect(() => {
    if (
      !mapping ||
      !proposal ||
      autoMapped.current ||
      proposal.finish.length === 1
    )
      return;
    if (calibrated && !rescan.current) return;
    autoMapped.current = true;
    rescan.current = false;
    void task(async () => {
      const value = await storeCalibration(proposal);
      setSaved(value);
      setCal(value);
      setTiles(true);
      trackGrid.manual();
      if (result) setResult(await api<Result>(base + "/results"));
      if (mode === "scale") seek(value.reference ?? 0);
      setNotice(mappingNotice(value));
    });
  }, [proposal, mapping]);
  useEffect(() => {
    if (!mapping || !calibrated || updated || result?.bird) return;
    let live = true;
    setTrackBird(null);
    setMapFailed(false);
    api<BirdProjection>(base + "/overhead")
      .then((view) => live && setTrackBird(view))
      .catch(() => live && setMapFailed(true));
    return () => {
      live = false;
    };
  }, [saved, mapping, updated, result?.bird]);
  // Look for cars as soon as a new video reaches the Cars step.
  useEffect(() => {
    if (
      !editing ||
      mode !== "select" ||
      autoFound.current ||
      boxTool ||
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
  function scanAgain() {
    setShowGrid(true);
    autoMapped.current = false;
    rescan.current = true;
    setPlaying(false);
    trackGrid.scan(frame, prefs.dotted);
  }
  function adjustGrid() {
    setAdjusting(true);
    if (mode !== "scale") switchMode("scale");
  }
  const showLap = useCallback(
    (car: number, next?: Lap) => {
      focusCar(car);
      selectLap(next);
    },
    [focusCar, selectLap],
  );
  const inspectLap = useCallback((target: Lap, elapsed: number) => {
    setPlaying(false);
    setLap(target);
    setFrame(traceFrame(target, elapsed));
  }, []);
  const replayPane = useRef<HTMLDivElement>(null);
  const showFrame = useCallback(() => {
    replayPane.current?.scrollIntoView({ block: "center" });
  }, []);
  const renameSelected = (id: number, name: string) =>
    setCars((current) =>
      current.map((c) => (c.id === id ? { ...c, name } : c)),
    );
  const trackSettings: TrackSettings = {
    grid: calibrated
      ? saved.tile_points?.length
        ? `50 cm tiles, ${saved.tile_points.length} corners matched`
        : "Measured from four marked corners"
      : "Not mapped yet",
    finish: saved.finish.length === 2 ? "Set. Lap times use it" : "Not set yet",
    limits: saved.drive_mask?.outer.length
      ? "On. Anything off the track is ignored"
      : "Ignore anything off the track",
    lens: v.lens ? "Correction is on" : "Straighten curved edges",
    onGrid: adjustGrid,
    onFinish: calibrated && !updated ? openFinish : () => switchMode("finish"),
    onLimits: calibrated && !updated ? openLimits : undefined,
    onLens: adjustGrid,
  };
  const searching = mode === "scale" && trackGrid.state.kind === "searching";
  const trackGuided =
    !job &&
    mode === "scale" &&
    !adjusting &&
    (calibrated || trackGrid.state.kind !== "manual");
  const [showGrid, setShowGrid] = useState(true);
  const verified = useVerifiedGrid(
    v,
    saved,
    mapping && trackGuided && !updated && !searching,
  );
  const gridEdits = trackGuided
    ? showGrid
      ? verified
      : undefined
    : autoScale
      ? trackGrid.edits
      : undefined;
  const overhead =
    calibrated && !searching ? (result?.bird ?? trackBird) : null;
  const scanFailed =
    trackGrid.state.kind === "manual" && trackGrid.state.message;
  const firstEnd = Math.min(v.frames, Math.max(2, Math.round(30 * v.fps))) - 1;
  const rangeKind = !ranged
    ? "whole"
    : start === 0 && v.duration > 40 && end === firstEnd
      ? "first"
      : "part";
  if (sessionData) {
    return (
      <Suspense fallback={<p>Opening session…</p>}>
        <AnalysisDesk
          data={sessionData}
          library={library}
          showLibrary={surface === "library"}
          onSessions={() => showShelf(result ? v : undefined)}
          choose={openRecording}
          exit={(next, position) => {
            setSurface("editor");
            setAdjusting(false);
            if (next === "finish") {
              openFinish();
            } else if (next === "review" && result) {
              setMode("review");
              seek(position);
            } else {
              switchMode(
                next === "review" ? (calibrated ? "select" : "scale") : next,
              );
            }
          }}
        />
      </Suspense>
    );
  }
  const player = (
    <RacePlayer
      playbackRate={rate}
      onRate={setRate}
      gridPreview={
        !locked && !playing && gridEdits?.data.reference === frame
          ? gridEdits
          : undefined
      }
      finding={finding}
      suggestions={
        boxTool ? [] : suggestions.map((s, i) => (matches[i] ? null : s.bbox))
      }
      range={
        mode === "select" ? { start, end, change: changeRange } : undefined
      }
      lap={selectedLap}
      onCar={focusCar}
      onExitLap={() => selectLap()}
      {...{
        frame,
        setFrame,
        playing,
        setPlaying,
        seek,
        mode,
        result,
        focus,
        cars,
        start,
        cal,
        click,
        active,
      }}
      onBox={(box) => place(box[0] + box[2] / 2, box[1] + box[3] / 2, box)}
      disabled={locked || autoScale || trackGuided}
      video={v}
    />
  );
  const records = mode === "review" && focus && result && (
    <CarRecords
      result={result}
      video={v}
      frame={frame}
      focus={focus}
      selected={selectedLap}
      onCar={focusCar}
      onLap={selectLap}
      onFinish={locked ? undefined : openFinish}
    />
  );
  return (
    <>
      <Suspense fallback={<p>Loading session…</p>}>
        {renaming && nameTarget && (
          <CarNameDialog
            car={nameTarget}
            saved={savedName}
            save={saveName}
            close={() => setRenaming(false)}
          />
        )}
        {finishView && (
          <OverheadFinish
            view={finishView}
            car={result?.bird ? focus : undefined}
            cars={result?.bird === finishView ? result.cars : undefined}
            hasLine={saved.finish.length === 2}
            onClose={() => setFinishView(null)}
            onCamera={() => {
              setSurface("editor");
              setFinishView(null);
              switchMode("finish");
            }}
            onSave={saveOverheadFinish}
          />
        )}
        {limitsView && (
          <DriveMask
            view={limitsView}
            value={saved.drive_mask}
            onClose={() => setLimitsView(null)}
            onSave={async (mask) => {
              const value = await api<Cal>(base + "/calibration", {
                method: "PUT",
                body: JSON.stringify({ ...saved, drive_mask: mask }),
              });
              setSaved(value);
              setCal(value);
              setSearch(null);
              setNotice(
                mask
                  ? "Track limits saved. Start tracking to use them."
                  : "Track limits cleared.",
              );
            }}
          />
        )}
        {inspection && (
          <GridInspector
            video={v}
            data={inspection}
            correction={
              cal.finish.length !== 1 && !(mode === "review" && updated)
                ? { cal: mode === "review" ? saved : cal, apply: applyTiles }
                : undefined
            }
            onClose={() => setInspection(null)}
          />
        )}
      </Suspense>
      <div className="command">
        <nav className="stepper" aria-label="Steps">
          {steps.map(([key, title], i) => {
            const current =
              key === mode || (mode === "finish" && key === "scale");
            const done = !current && stepDone[key];
            return (
              <button
                key={key}
                type="button"
                aria-current={current ? "step" : undefined}
                data-done={done || undefined}
                disabled={locked}
                onClick={() => {
                  if (key === "scale") setAdjusting(false);
                  if (key === "review") openAnalysis();
                  else switchMode(key);
                }}
              >
                <b aria-hidden="true">
                  {done ? <Check size={14} strokeWidth={3} /> : i + 1}
                </b>
                {title}
                {key === "scale" && updated && <i title="Unsaved changes" />}
              </button>
            );
          })}
        </nav>
        <div className="push" />
        {result && mode === "review" && (
          <button
            className="fit-indicator"
            disabled={locked || updated}
            onClick={() => {
              setPlaying(false);
              showShelf(v);
            }}
          >
            Save session
          </button>
        )}
        <button
          className="fit-indicator"
          disabled={!!job || busy || external}
          onClick={() => openAnalysis("library")}
        >
          Back to sessions
        </button>
        {result && mode === "review" && (
          <TimingActions
            cars={result.cars}
            fps={v.fps}
            base={base}
            locked={locked}
            onGrid={adjustGrid}
            onFinish={openFinish}
            onLimits={calibrated && !updated ? openLimits : undefined}
          />
        )}
        {calibrated && (
          <button
            className="fit-indicator track-limits-toggle"
            onClick={openLimits}
            disabled={locked || updated}
            title={
              updated
                ? "Save your calibration before editing limits"
                : "Detect or edit the track boundary and exclude obstacles"
            }
          >
            <Pentagon size={15} /> Track limits
            {saved.drive_mask?.outer.length ? " · On" : ""}
          </button>
        )}
        {prefs.technical && mode === "review" && fit && (
          <button
            className="fit-indicator"
            disabled={locked}
            onClick={() => inspect(saved)}
            title={
              fitMode +
              ". Leave-one-out RMS on " +
              fit.used +
              " accepted seam intersections. Inspect the measured points and projected grid."
            }
          >
            <TrackMap size={15} />
            {fit.used} points <span>· {fit.rms_cm.toFixed(1)} cm RMS</span>
            <ChevronRight size={14} />
          </button>
        )}
        {prefs.technical && (
          <div className="format">
            <Monitor size={15} />
            {v.width} × {v.height}
            <i />
            {v.fps.toFixed(2)} fps
            <i />
            {mode === "review" &&
            result &&
            (result.start_frame > 0 || savedEnd < v.frames - 1)
              ? `F${result.start_frame} to F${savedEnd}`
              : v.frames + " frames"}
          </div>
        )}
      </div>
      {settingsOpen && (
        <Settings
          close={closeSettings}
          track={trackSettings}
          info={device}
          error={probeError}
          options={options}
          onOptions={(next) => {
            setOptions(next);
            saveEnginePreferences(next);
          }}
          locked={locked}
        />
      )}
      {(guide.open || guide.following) && (
        <SessionGuide
          guide={guide}
          locked={locked}
          progress={{
            mode,
            ranged,
            calibrated,
            changed: updated,
            longVideo: v.duration > 40,
            trackGuided,
            hasReplay: !!result,
            grid: trackGrid.state.kind,
            corners: cal.points.length,
            finishPoints: cal.finish.length,
            lineSaved: saved.finish.length === 2,
            lineChanged:
              updated &&
              (cal.finish_reference !== saved.finish_reference ||
                JSON.stringify(cal.finish) !== JSON.stringify(saved.finish)),
            cars: cars.length,
            tracking: !!job,
            laps: focus?.laps.length ?? 0,
            detector: !!device?.rf_detr,
          }}
          grid={adjustGrid}
          finish={openFinish}
          track={() => switchMode(result ? "review" : "select")}
        />
      )}
      {busy && !job && !finding && (
        <div className="banner" role="status">
          <LoaderCircle className="spin" size={15} />
          Working…
        </div>
      )}
      {(error || notice) && (
        <div className={"banner " + (error ? "warn" : "")} role="status">
          {error ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
          {error || notice}
          <button
            aria-label="Dismiss"
            onClick={() => {
              setError("");
              setNotice("");
            }}
          >
            <X size={17} />
          </button>
        </div>
      )}
      {job && (
        <FlowHead
          title={
            "Following " + listNames(cars.length ? cars : (result?.cars ?? []))
          }
          sub={
            Math.round(job.progress * 100) +
            "% done. Track Metric opens here when it finishes." +
            (prefs.technical && job.message ? " " + job.message : "")
          }
        >
          <button
            type="button"
            className="text-btn"
            onClick={() =>
              task(async () => {
                await api("/jobs/" + job.id + "/cancel", { method: "POST" });
              })
            }
          >
            Cancel
          </button>
          <div
            className="flow-progress"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(job.progress * 100)}
          >
            <i style={{ width: job.progress * 100 + "%" }} />
          </div>
        </FlowHead>
      )}
      {mode === "review" &&
        !result?.bird &&
        !calibrated &&
        !result?.bird_error &&
        !job && (
          <GridShortcut
            search={trackGrid}
            open={openGridSetup}
            disabled={locked}
            count={cal.points.length}
          />
        )}
      {mode === "review" &&
        !result?.bird &&
        (calibrated || result?.bird_error) && (
          <div
            className={"banner" + (result?.bird_error ? " warn" : "")}
            role="status"
          >
            <TrackMap size={16} />
            {result?.bird_error ||
              "Calibrate the track to see the overhead view and measure speed."}
            <button disabled={locked} onClick={() => switchMode("scale")}>
              Calibrate <ChevronRight size={15} />
            </button>
          </div>
        )}
      {!job && trackGuided && (
        <CalibrationStatus
          searching={searching}
          calibrated={calibrated}
          ready={!!overhead}
          failed={!searching && (!!scanFailed || (!overhead && mapFailed))}
          count={saved.tile_points?.length}
        />
      )}
      {!job && (mode === "scale" || mode === "finish") && !trackGuided && (
        <FlowHead
          title={
            mode === "finish"
              ? "Mark the finish line"
              : calibrated || adjusting
                ? "Adjust the grid"
                : "We need a little help with this track"
          }
          sub={
            mode === "finish"
              ? "Click both ends of a line across one lane. Every car should pass it once per lap."
              : calibrated || adjusting
                ? "Fine-tune the floor grid if speeds look wrong. Most tracks never need this."
                : "Studio could not find the floor tiles by itself. Show it four tile corners and it can do the rest."
          }
        >
          {calibrated && mode === "scale" && (
            <button
              type="button"
              className="text-btn"
              onClick={() => setAdjusting(false)}
            >
              Back to the map
            </button>
          )}
        </FlowHead>
      )}
      {!job && mode === "select" && (
        <FlowHead
          title="Which cars do you want to follow?"
          sub={
            <span role="status">
              {finding
                ? "Looking for cars. You can switch to manual selection now."
                : redraw
                  ? `Draw a new box around ${redraw.name}. Press Esc to cancel.`
                  : boxTool
                    ? "Draw a tight box around the new car or click its centre. Press Esc to cancel."
                    : awayFromStart && cars.length
                      ? "Choose Add manually to return to the starting frame and keep your cars."
                      : cars.length >= maxCars
                        ? "All six cars are selected. Remove one to add another."
                        : "Click a car or draw a box around it. Repeat for each car you want to follow."}
            </span>
          }
        >
          <div className="cp-actions">
            {boxTool ? (
              <button
                type="button"
                className="text-btn"
                onClick={() => {
                  setBoxTool(null);
                  setError("");
                }}
              >
                <X size={16} /> Cancel
              </button>
            ) : (
              <button
                type="button"
                className="text-btn"
                disabled={
                  busy || external || cars.length >= maxCars || scanFrame >= end
                }
                onClick={() => drawCar()}
              >
                <MousePointerSquareDashed size={16} /> Add manually
              </button>
            )}
            <button
              className="cta"
              disabled={
                !cars.length || start >= end || checking || locked || !!boxTool
              }
              title={`F${start} to F${end}`}
              onClick={() => startJob("track")}
            >
              <Play fill="currentColor" size={15} />
              {resume
                ? "Resume from F" + start
                : cars.length
                  ? `Follow ${cars.length} ${cars.length === 1 ? "car" : "cars"}`
                  : "Pick a car to follow"}
            </button>
          </div>
        </FlowHead>
      )}
      {job ? (
        <div className="desk">
          {(result?.bird ?? trackBird) ? (
            <TrackFromAbove
              view={result?.bird ?? trackBird}
              waiting=""
              note="Lap times appear when tracking finishes"
            />
          ) : (
            player
          )}
          <FinishWhileTracking
            hasLine={saved.finish.length === 2}
            canPlace={calibrated && !updated && !busy}
            onPlace={openFinish}
          />
        </div>
      ) : trackGuided ? (
        <>
          <div className="desk track-desk" data-scanning={searching}>
            {player}
            <TrackFromAbove
              view={overhead}
              waiting={
                searching
                  ? "Waiting for the floor scale"
                  : mapFailed
                    ? "Check the grid or mark four corners"
                    : "Building the overhead view…"
              }
              note={
                verified?.changed
                  ? "Save to update this view"
                  : overhead && showGrid
                    ? "50 cm grid"
                    : undefined
              }
            >
              {overhead && showGrid && <FloorGrid view={overhead} />}
              {overhead && saved.drive_mask && (
                <LimitsOutline view={overhead} value={saved.drive_mask} />
              )}
            </TrackFromAbove>
          </div>
          <div className="flow-actions">
            {overhead && (
              <button
                type="button"
                className="text-btn"
                aria-pressed={showGrid}
                onClick={() => setShowGrid(!showGrid)}
              >
                {showGrid ? "Hide grid" : "Show grid"}
              </button>
            )}
            {verified && verified.data.reference !== frame && (
              <button
                type="button"
                className="text-btn"
                onClick={() => {
                  setShowGrid(true);
                  seek(verified.data.reference);
                }}
              >
                Show corners
              </button>
            )}
            {verified?.message && <span role="status">{verified.message}</span>}
            {verified?.changed && (
              <button
                type="button"
                className="text-btn"
                disabled={locked || verified.pending}
                onClick={verified.undo}
              >
                Undo
              </button>
            )}
            <button
              type="button"
              className="text-btn"
              disabled={
                locked || searching || verified?.pending || verified?.changed
              }
              onClick={scanAgain}
            >
              <RotateCcw size={15} /> Scan again
            </button>
            <button
              type="button"
              className="text-btn"
              disabled={locked || verified?.pending || verified?.changed}
              onClick={() => {
                if (searching) trackGrid.manual();
                adjustGrid();
              }}
            >
              <TrackMap size={15} />{" "}
              {searching ? "Mark four corners" : "Adjust the grid"}
            </button>
            <button
              type="button"
              className="cta"
              disabled={!calibrated || locked || searching || verified?.pending}
              onClick={() =>
                verified?.changed
                  ? task(() => applyCalibration(verified.cal, true))
                  : switchMode(result ? "review" : "select")
              }
            >
              {verified?.pending
                ? "Checking grid…"
                : verified?.changed
                  ? "Save grid"
                  : result
                    ? "Looks right, back to Track Metric"
                    : "Looks right, choose cars"}{" "}
              <ChevronRight size={16} />
            </button>
          </div>
        </>
      ) : (
        <div
          ref={replayPane}
          className="desk"
          data-scanning={mode === "select" && finding}
        >
          {player}
          {mode === "review" && focus && result ? (
            <MonitorPanel
              {...{ frame, seek, locked }}
              rf={canScan}
              fps={v.fps}
              car={focus}
              result={result}
              onCar={focusCar}
              rename={openName}
              records={records}
              recover={() => startJob("recover")}
              retry={() =>
                checking
                  ? setNotice("Wait for the hardware check to finish.")
                  : startJob("retry")
              }
              reselect={reselect}
              canReselect={frame < savedEnd}
            />
          ) : mode === "select" ? (
            <CarPicker
              video={v}
              frame={frame}
              imageFrame={start}
              cars={cars}
              suggestions={suggestions}
              matches={matches}
              finding={finding}
              scanned={scanned}
              canFind={
                !locked &&
                !checking &&
                !!device?.rf_detr &&
                !playing &&
                scanFrame < end
              }
              onFind={findCars}
              pick={pickSuggestion}
              redraw={drawCar}
              focus={(id) => {
                setBoxTool(null);
                setActive(id);
                seek(start);
              }}
              rename={renameSelected}
              remove={(id) => {
                setBoxTool(null);
                setError("");
                const rest = cars.filter((c) => c.id !== id);
                setCars(rest);
                if (active === id) setActive(rest[0]?.id ?? 0);
              }}
              range={
                <>
                  <div
                    className="segments"
                    role="group"
                    aria-label="How much of the video"
                  >
                    {v.duration > 40 && (
                      <button
                        type="button"
                        aria-pressed={rangeKind === "first"}
                        onClick={() => changeRange(0, firstEnd, 0)}
                      >
                        First 30 s
                      </button>
                    )}
                    <button
                      type="button"
                      aria-pressed={rangeKind === "part"}
                      onClick={() =>
                        setNotice(
                          "Drag the ends of the bar under the video, or press I and O to mark the first and last frames.",
                        )
                      }
                    >
                      Choose part
                    </button>
                    <button
                      type="button"
                      aria-pressed={rangeKind === "whole"}
                      onClick={() => changeRange(0, v.frames - 1, 0)}
                    >
                      Whole video
                    </button>
                  </div>
                  <small>
                    {stamp((end - start + 1) / v.fps)} from{" "}
                    {stamp(start / v.fps)}
                  </small>
                </>
              }
              footer={
                <>
                  {result && !cars.length && (
                    <button
                      type="button"
                      className="text-btn"
                      onClick={() => {
                        setStart(result.start_frame);
                        setEnd(savedEnd);
                        setCorrecting(false);
                        setSearch(null);
                        setCars(savedBoxes(result));
                        setActive(result.cars[0].id);
                        seek(result.start_frame);
                      }}
                    >
                      <RotateCcw size={14} />
                      Use the cars from last time
                    </button>
                  )}
                  {!calibrated && (
                    <p className="muted">
                      Without the floor grid you get lap times but no speed.{" "}
                      <button
                        type="button"
                        className="text-btn inline"
                        onClick={() => switchMode("scale")}
                      >
                        Map the track
                      </button>
                    </p>
                  )}
                </>
              }
            />
          ) : (
            <CalibrationPanel
              pause={() => setPlaying(false)}
              {...{
                v,
                mode,
                frame,
                cal,
                saved,
                tiles,
                trackGrid,
                fit,
                fitMode,
                locked,
                updated,
                lineOnly,
                switchMode,
                seek,
                setCal,
                setTiles,
                inspect,
                applyTiles,
                openFinish,
                task,
                reloadLens,
                save,
              }}
            />
          )}
        </div>
      )}
      {!job && mode === "review" && focus && result && (
        <>
          {result.calibration && records}
          <Suspense fallback={<p>Loading session…</p>}>
            <ReviewDetails
              fps={v.fps}
              onCalibrate={() => switchMode("scale")}
              {...{
                result,
                focus,
                selectedLap,
                frame,
                locked,
                seek,
                openFinish,
                selectLap,
                focusCar,
                showLap,
                inspectLap,
                showFrame,
              }}
            />
          </Suspense>
        </>
      )}
      {prefs.technical && (
        <footer className="foot">
          <span>
            {mode === "review" && result?.bird
              ? (fit ? fitMode : result.bird.source) +
                (fit
                  ? ""
                  : result.bird.rectified
                    ? " · Lens correction on"
                    : " · Lens correction off") +
                (result.bird.fixed
                  ? " · Assuming a fixed camera"
                  : " · Aligned " +
                    result.bird.aligned +
                    " / " +
                    result.bird.total +
                    " frames")
              : mode === "review" && result?.engine === "motion-lock"
                ? "Single-car tracking · Auto recovery"
                : (v.camera?.lens ?? "RC Track Studio")}
            {v.camera?.equivalent_mm && !(mode === "review" && result?.bird)
              ? " · " + v.camera.equivalent_mm + " mm equivalent"
              : ""}
          </span>
          <span>
            {mode === "review"
              ? result?.bird
                ? [
                    result?.association?.reid
                      ? `Vehicle ReID matches · ${result.association.reid.reidentified}`
                      : result?.engine === "joint"
                        ? "Multiple cars"
                        : "",
                    result?.recovery?.device &&
                      `RF-DETR · ${result.recovery.device === "cuda" ? "GPU" : result.recovery.fallback ? "CPU fallback" : "CPU"} · ${result.recovery.confirmed ?? 0} confirmed`,
                    result?.bidirectional &&
                      `Bidirectional · ${result.bidirectional.accepted} recovered`,
                    result?.limits_applied && "Limits applied",
                  ]
                    .filter(Boolean)
                    .join("   /   ") ||
                  "Gray marks insufficient speed data. Gaps indicate missing positions."
                : result?.association?.reid
                  ? `Vehicle ReID matches · ${result.association.reid.reidentified}`
                  : "Speed and distance use consecutive observations only."
              : mode === "select"
                ? "Choose a duration from the playhead or use I and O to mark the first and last frames."
                : mode === "scale"
                  ? trackGrid.state.kind === "searching"
                    ? "Select Mark corners instead to stop the search and set the scale by hand."
                    : previewGrid
                      ? "Review the detected grid or choose manual corners."
                      : "Use four corners of a measured rectangle on the same frame."
                  : v.lens
                    ? "Checkerboard lens correction is active."
                    : "Use a checkerboard video to correct lens distortion."}
          </span>
        </footer>
      )}
    </>
  );
}
function listNames(cars: { name: string }[]) {
  const names = cars.map((c) => c.name);
  return names.length <= 1
    ? (names[0] ?? "your cars")
    : names.slice(0, -1).join(", ") + " and " + names.at(-1);
}
