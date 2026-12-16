import TrackMetric from "./replay/TrackMetric";
import { FloorGrid, useVerifiedGrid } from "./calibration/VerifiedGrid";
import CalibrationStatus from "./calibration/CalibrationStatus";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState, useRef, type ReactNode } from "react";
import {
  Upload,
  Ruler,
  Flag,
  Trash2,
  LogOut,
  RotateCcw,
  Pentagon,
  Zap,
  Check,
  LoaderCircle,
  X,
  BookOpen,
  Monitor,
  Undo2,
  Play,
  CheckCircle2,
  ChevronRight,
  AlertCircle,
  Map as TrackMap,
  ArrowRight,
  Settings as Gear,
} from "lucide-react";
import { api } from "./api";
import Recordings from "./library/Recordings";
import { captureDraft, restoreDraft, savedBoxes, type Draft } from "./library/drafts";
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
import { carColor } from "./replay/paths";
import RacePlayer, { type Mode } from "./replay/RacePlayer";
import { stamp } from "./analysis/AnalysisRange";
import { sameCenter, selectionTarget, type Suggestion } from "./analysis/selection";
import RaceCharts from "./replay/RaceCharts";
import BirdView from "./replay/BirdView";
import LensPanel from "./calibration/LensPanel";
import type { DeviceInfo } from "./analysis/EnginePanel";
import { enginePreferences, saveEnginePreferences } from "./analysis/engine";
import DriveMask, { LimitsOutline } from "./calibration/DriveMask";
import OverheadFinish from "./calibration/OverheadFinish";
import { floorLine } from "./calibration/finishLine";
import type { BirdProjection } from "./types";
import TileFit from "./calibration/TileFit";
import AutoTiles, { GridShortcut } from "./calibration/AutoTiles";
import { useTrackGrid } from "./calibration/useTrackGrid";
import GridInspector from "./calibration/GridInspector";
import MonitorPanel from "./replay/MonitorPanel";
import CarNameDialog from "./analysis/CarNameDialog";
import LapTiming from "./replay/LapTiming";
import CarRecords from "./replay/CarRecords";
import type { Lap } from "./types";
import "./pit.css";
import { QuickGuide, SessionGuide, useGuide } from "./guide/QuickGuide";
import Settings, { type TrackSettings } from "./flow/Settings";
import { usePreferences } from "./flow/preferences";
import { CarPicker, FinishWhileTracking, FlowHead, TrackFromAbove } from "./flow/Flow";
import TimingDesk, { TimingActions } from "./replay/TimingDesk";
import { comparisonPair } from "./replay/lapComparison";
import { bestLap, defaultComparison, floorToOverhead, gainColors, trace, traceFrame, type LapRef } from "./replay/chrono";
import type { Marks } from "./replay/BirdView";

const LapAnalysis = lazy(() => import("./replay/LapAnalysis"));
const RaceTabs = lazy(() => import("./replay/RaceTabs"));

function SessionDetails({ collapsed, children }: { collapsed: boolean; children: ReactNode }) {
  const [expanded, setExpanded] = useState(false);
  const content = <Suspense fallback={<p>Loading session…</p>}>{children}</Suspense>;
  if (!collapsed) return content;
  return (
    <details className="more-data" open={expanded} onToggle={(e) => setExpanded(e.currentTarget.open)}>
      <summary>
        <ChevronRight size={16} /> Session details{" "}
        <small>Full session, standings, braking and consistency</small>
      </summary>
      {expanded && content}
    </details>
  );
}

const welcomeArt = new URL("./guide/images/camera.webp", import.meta.url).href;

type User = { username: string; desktop: boolean; rf_detr: boolean };
type SearchResult = { candidates: Suggestion[]; device: "cpu" | "cuda"; fallback: boolean };
type Session = { video: Video; result: Result | null; job?: Job; draft?: ReturnType<typeof restoreDraft> };
const emptyCal: Cal = { width: 0.5, height: 0.5, points: [], finish: [] };
const recordingCal = (video: Video): Cal =>
  video.calibration ?? { ...emptyCal, ...video.timing };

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
const logo = (
  <div className="brand" aria-label="RC Track Studio">
    <svg width="40" height="31" viewBox="0 0 44 34" aria-hidden="true">
      <path
        fill="currentColor"
        d="M1 29 13 5h9L10 29zm13 0L26 5h9L23 29zm13 0 6-12h9l-6 12zM36 11l3-6h5l-3 6z"
      />
    </svg>
    <b>
      RC TRACK <span>STUDIO</span>
    </b>
  </div>
);
function uploadFile(f: File, progress: (n: number) => void) {
  return new Promise<Video>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/videos");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(e.loaded / e.total);
    };
    xhr.onerror = () =>
      reject(new Error("Connection lost. Check the local server."));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else
        reject(
          new Error(
            xhr.status === 422
              ? "Could not read this video. Try an H.264 MP4 file."
              : xhr.response?.detail || "Import failed. Try again.",
          ),
        );
    };
    const form = new FormData();
    form.append("file", f);
    xhr.send(form);
  });
}

export default function App() {
  const [drafts] = useState(() => new Map<string, Draft>());
  const [user, setUser] = useState<User | null>(),
    [library, setLibrary] = useState<Library>([]),
    [session, setSession] = useState<Session>();
  const [error, setError] = useState(""),
    [loading, setLoading] = useState(false),
    [locked, setLock] = useState(false);
  const guide = useGuide();
  const prefs = usePreferences();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [appOptions, setAppOptions] = useState(enginePreferences);
  const [transfer, progress] = useState<number | null>(null),
    [drag, setDrag] = useState(false);
  const [device, setDevice] = useState<DeviceInfo | null>(null);
  const [probeError, setProbeError] = useState("");
  useEffect(() => {
    if (!user) return;
    let live = true;
    api<DeviceInfo>("/device")
      .then(info => { if (live) { setDevice(info); setProbeError(""); } })
      .catch(() => { if (live) setProbeError("Hardware check failed. CPU tracking is available."); });
    return () => { live = false; };
  }, [user]);
  const file = useRef<HTMLInputElement>(null);
  const disabled = locked || loading;
  const videos = async () => {
    const rows = await api<Library>("/videos");
    setLibrary(rows);
    return rows;
  };
  async function load(id: string, job?: Job) {
    const video = await api<Video>("/videos/" + id);
    const result = video.tracked
      ? await api<Result>("/videos/" + id + "/results")
      : null;
    const draft = job ? undefined : restoreDraft(drafts.get(id), video, result, recordingCal(video));
    setSession({ video, result, job, draft });
  }
  async function run(fn: () => Promise<void>) {
    setError("");
    setLoading(true);
    try {
      await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
      progress(null);
    }
  }
  const init = async () => {
    const me = await api<User>("/me").catch(async (e) => {
      const health = await api<{ desktop: boolean }>("/health");
      if (health.desktop) throw e;
      return null;
    });
    setUser(me);
    if (!me) return;
    const [items, jobs] = await Promise.all([videos(), api<Job[]>("/jobs")]);
    const choice = jobs[0]?.video_id ?? items[0]?.id;
    if (choice) await load(choice, jobs[0]);
  };
  useEffect(() => {
    void run(init);
  }, []);
  const upload = (f?: File) => {
    if (!f || disabled) return;
    if (!/\.(mp4|mov|avi|webm|mkv)$/i.test(f.name))
      return setError("Choose an MP4, MOV, AVI, MKV or WebM video.");
    if (!f.size || f.size > 512 * 1024 ** 2)
      return setError("Choose a nonempty video up to 512 MB.");
    progress(0);
    void run(async () => {
      const data = await uploadFile(f, progress);
      await videos();
      await load(data.id);
    });
  };
  const notice = error && (
    <div className="banner warn" role="alert">
      <AlertCircle size={17} />
      {error}
      <button aria-label="Dismiss" onClick={() => setError("")}>
        <X size={17} />
      </button>
    </div>
  );
  if (!user)
    return (
      <main className="lobby">
        {logo}
        {user === undefined ? (
          error ? (
            <>
              <p>Could not connect. Check that RC Track Studio is running.</p>
              <button className="cta" onClick={() => run(init)}>
                Reconnect
              </button>
            </>
          ) : (
            <LoaderCircle className="spin" />
          )
        ) : (
          <form
            className="pane"
            onSubmit={(e) => {
              e.preventDefault();
              const data = new FormData(e.currentTarget);
              void run(async () => {
                await api("/login", {
                  method: "POST",
                  body: JSON.stringify(Object.fromEntries(data)),
                });
                await init();
              });
            }}
          >
            <h2>Sign in to your workspace</h2>
            <input
              name="username"
              required
              placeholder="Username"
              autoComplete="username"
            />
            <input
              type="password"
              name="password"
              required
              placeholder="Password"
              autoComplete="current-password"
            />
            <button className="cta" disabled={loading}>
              Sign in
            </button>
            {notice}
          </form>
        )}
      </main>
    );
  const choose = () => file.current?.click();
  const v = session?.video;
  return (
    <div
      className="studio"
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes("Files")) return;
        e.preventDefault();
        if (!disabled) setDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null))
          setDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        if (e.dataTransfer.files.length > 1)
          setError("Import one video at a time.");
        else upload(e.dataTransfer.files[0]);
      }}
    >
      <header className="mast">
        <div className="shell mast-inner">
          {logo}
          <div className="divider" />
          <Recordings
            library={library}
            hasDraft={id => drafts.has(id)}
            current={v}
            disabled={disabled}
            select={(id) => { if (id !== v?.id) void run(() => load(id)); }}
            moved={(id, folder) => setLibrary((items) =>
              items.map((item) => item.id === id ? { ...item, folder } : item)
            )}
          />
          <div className="push" />
          {prefs.technical && <span className="local-status" title={device ? [device.gpu_name,device.reason].filter(Boolean).join(" · ") : probeError || "Checking GPU support…"}>
            {device?.recommended === "cuda" ? <><Zap size={14}/> GPU recommended</> : probeError ? "CPU mode" : device ? "CPU ready" : "Checking GPU…"}
          </span>}
          {(prefs.technical || !user.desktop) && <span className="local-status">
            <i />
            {user.desktop ? "On device" : user.username}
          </span>}
          <button
            className="tour-link"
            title="Quick guide"
            aria-label="Quick guide"
            aria-haspopup="dialog"
            onClick={guide.show}
          >
            <BookOpen size={18} /><span>Guide</span>
          </button>
          <button
            className="tour-link"
            aria-haspopup="dialog"
            disabled={disabled && !session}
            onClick={() => setSettingsOpen(true)}
          >
            <Gear size={18} /><span>Settings</span>
          </button>
          <input
            hidden
            type="file"
            ref={file}
            accept=".mp4,.mov,.avi,.webm,.mkv"
            onChange={(e) => {
              upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <button
            className="cta import"
            disabled={disabled}
            onClick={choose}
            title="MP4, MOV, AVI, MKV or WebM up to 512 MB"
          >
            <Upload size={17} strokeWidth={2.3} />
            <span>Import video</span>
          </button>
          {!user.desktop && (
            <button
              className="icon-btn"
              disabled={disabled}
              aria-label="Sign out"
              onClick={() =>
                run(async () => {
                  await api("/logout", { method: "POST" });
                  drafts.clear();
                  guide.stop();
                  setUser(null);
                  setSession(undefined);
                  setLibrary([]);
                })
              }
            >
              <LogOut size={18} />
            </button>
          )}
        </div>
      </header>
      <main className="shell">
        {notice}
        {loading && (
          <div className="banner" role="status">
            <LoaderCircle size={17} className="spin" />
            {transfer == null
              ? "Loading recording…"
              : transfer === 1
                ? "Reading video…"
                : "Importing video " + Math.round(transfer * 100) + "%"}
            {transfer != null && <progress max="1" value={transfer} />}
          </div>
        )}
        {session ? (
          <Workspace
            key={session.video.id}
            initial={session}
            guide={guide}
            drafts={drafts}
            device={device}
            probeError={probeError}
            onLock={setLock}
            external={loading}
            settingsOpen={settingsOpen}
            closeSettings={() => setSettingsOpen(false)}
          />
        ) : (
          !loading && (
            <>
              <section className="welcome">
                <div>
                  <h1>See where your lap time goes</h1>
                  <p>
                    Add a video of your race. Studio finds the track and the cars, then shows your laps,
                    speed and racing line.
                  </p>
                  <button className="cta" onClick={choose}>
                    <Upload size={18} />
                    Choose a race video
                  </button>
                  <small>Or drop a file anywhere. Your video stays on this computer.</small>
                  <button className="tour-start" aria-haspopup="dialog" onClick={guide.show}>
                    <BookOpen size={17} /> See how to time your first lap <ChevronRight size={15} />
                  </button>
                </div>
                <div className="welcome-art">
                  <img src={welcomeArt} alt="A camera view of a Mini-Z track with cars racing" />
                </div>
              </section>
              <section className="welcome-tips" aria-label="Tips for filming">
                <div>
                  <b>Fix the camera in place</b>
                  <span>Use a tripod or a shelf. No panning or zooming.</span>
                </div>
                <div>
                  <b>Show the whole track</b>
                  <span>A high corner of the room works well.</span>
                </div>
                <div>
                  <b>Keep the floor tiles visible</b>
                  <span>Studio uses 50 cm Mini-Z tiles to measure speed.</span>
                </div>
              </section>
            </>
          )
        )}
      </main>
      {drag && (
        <div className="drop-screen">
          <Upload size={42} />
          Drop to import video
        </div>
      )}
      {!session && guide.open && <QuickGuide guide={guide} initial="Video" choose={choose} />}
      {!session && settingsOpen && (
        <Settings
          close={() => setSettingsOpen(false)}
          info={device}
          error={probeError}
          options={appOptions}
          onOptions={(next) => {
            setAppOptions(next);
            saveEnginePreferences(next);
          }}
          locked={disabled}
        />
      )}
    </div>
  );
}
function Workspace({
  initial,
  guide,
  drafts,
  device,
  probeError,
  onLock,
  external,
  settingsOpen,
  closeSettings,
}: {
  initial: Session;
  guide: ReturnType<typeof useGuide>;
  drafts: Map<string, Draft>;
  device: DeviceInfo | null;
  probeError: string;
  onLock: (busy: boolean) => void;
  external: boolean;
  settingsOpen: boolean;
  closeSettings: () => void;
}) {
  const prefs = usePreferences();
  const [adjusting, setAdjusting] = useState(false);
  const [trackBird, setTrackBird] = useState<BirdProjection | null>(null);
  const [mapFailed, setMapFailed] = useState(false);
  const [compareRef, setCompare] = useState<LapRef>();
  const autoMapped = useRef(false);
  const rescan = useRef(false);
  const autoFound = useRef(false);
  const [v, setVideo] = useState(initial.video);
  const { draft } = initial;
  const [inspection, setInspection] = useState<GridInspection | null>(null);
  const base = "/videos/" + v.id;
  const [tiles, setTiles] = useState(() => draft?.tiles ?? (
    !v.calibration || [v.calibration.width, v.calibration.height].every(n => Number.isInteger(n * 2))
  ));
  const [job, setJob] = useState(initial.job),
    [result, setResult] = useState(initial.result);
  const [mode, setMode] = useState<Mode>(
    draft?.mode ?? (result ? "review" : v.calibration?.points.length ? "select" : "scale"),
  );
  const calibrationReturn = useRef<"select" | "review">(draft?.returnTo ?? (result ? "review" : "select"));
  const [frame, setFrame] = useState(() =>
    draft?.frame ?? (result ? reviewFrame(result, v.fps) : 0),
  );
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.5);
  const [media, setMedia] = useState<HTMLVideoElement | HTMLImageElement | null>(null);
  const [cars, setCars] = useState<Car[]>(() =>
    draft?.cars ?? (result ? savedBoxes(result) : []),
  );
  const [start, setStart] = useState(draft?.start ?? result?.start_frame ?? 0),
    [end, setEnd] = useState(draft?.end ?? result?.end_frame ?? v.frames - 1),
    [correcting, setCorrecting] = useState(draft?.correcting ?? false),
    [active, setActive] = useState(draft?.active ?? cars[0]?.id ?? 0);
  const savedEnd = result?.end_frame ?? v.frames - 1;
  const ranged = start > 0 || end < v.frames - 1;
  const awayFromStart = frame !== start && (ranged || cars.length > 0);
  const resume = correcting && cars.length === 1 && end === savedEnd && start > (result?.start_frame ?? 0);
  const [saved, setSaved] = useState(() => recordingCal(v)),
    [cal, setCal] = useState(draft?.cal ?? saved);
  const trackGrid = useTrackGrid(v, cal, tiles, start, !!job || external);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  useEffect(() => {
    const next = captureDraft(v, result, saved, {
      start, end, cars, active, correcting, tiles, cal, mode, returnTo: calibrationReturn.current,
    });
    if (next) drafts.set(v.id, next);
    else drafts.delete(v.id);
  }, [drafts, v, result, saved, start, end, cars, active, correcting, tiles, cal, mode]);
  const [search, setSearch] = useState<(SearchResult & { frame: number }) | null>(null);
  const [finding, setFinding] = useState(false);
  const scanned = !playing && mode === "select" && search?.frame === frame;
  const suggestions = scanned ? search.candidates : [];
  const matches = suggestions.map(s => frame === start ? selectionTarget(cars, active, s.bbox) : undefined);
  const scanFrame = ranged || cars.length ? start : frame;
  const [limitsView, setLimitsView] = useState<BirdProjection | null>(null);
  const [finishView, setFinishView] = useState<BirdProjection | null>(null);
  const [options, setOptions] = useState(enginePreferences);
  const checking = !device && !probeError;
  const analysis = {
    bidirectional: options.bidirectional,
    device: options.device === "cuda" && !device?.cuda_available ? "auto" : options.device,
    rf_detr: options.rf_detr && !!device?.rf_detr,
  };
  const canScan = !checking && (analysis.rf_detr || analysis.bidirectional);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(draft ? "Restored your setup from this session." : "");
  const locked = !!job || busy || finding || external;
  const focus = result?.cars.find((c) => c.id === active) ?? result?.cars[0];
  const [lap, setLap] = useState<Lap | undefined>(undefined);
  const selectedLap = mode === "review" && lap && focus?.laps.includes(lap) ? lap : undefined;
  const focusCar = useCallback((id: number) => {
    if (id === focus?.id) return;
    setLap(undefined);
    setActive(id);
  }, [focus?.id]);
  const selectLap = useCallback((next?: Lap) => {
    setLap(next);
    if (next) {
      setFrame(next.start_frame);
      setPlaying(true);
    } else {
      setPlaying(false);
    }
  }, []);
  const editing = cars.find((c) => c.id === active);
  const [renaming, setRenaming] = useState(false);
  const nameTarget = mode === "review" ? focus : editing;
  const original = result?.cars.find(c => c.id === nameTarget?.id);
  // A new interval may reuse the same slot for a completely different car.
  const sameSelection = !!original && cars.some(c =>
    c.id === original.id && (correcting ||
      (start === result?.start_frame && c.bbox.every((v, i) => v === original.bbox[i]))));
  const savedName = mode === "review" || sameSelection;
  function openName() {
    setPlaying(false);
    setRenaming(true);
  }
  async function saveName(name: string) {
    if (!nameTarget) return;
    const id = nameTarget.id;
    if (savedName && result) {
      await api(base + "/cars/" + id, { method: "PATCH", body: JSON.stringify({ name }) });
      setResult({ ...result, cars: result.cars.map(c => c.id === id ? { ...c, name } : c) });
    }
    if (mode === "select" || sameSelection)
      setCars(current => current.map(c => c.id === id ? { ...c, name } : c));
  }
  const seek = (n: number) => {
    if (selectedLap && (n < selectedLap.start_frame || n > selectedLap.end_frame)) setLap(undefined);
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
    onLock(!!job || busy);
  }, [job, busy]);
  useEffect(() => {
    if (!job) return;
    let stop = false,
      timer = 0;
    async function poll() {
      try {
        const update = await api<Job>("/jobs/" + job!.id);
        if (stop) return;
        if (update.status === "done") {
          const res = await api<Result>(base + "/results");
          if (stop) return;
          setResult(res);
          setMode("review");
          setActive(res.cars[0].id);
          setCars(savedBoxes(res));
          setStart(res.start_frame);
          setEnd(res.end_frame ?? v.frames - 1);
          setCorrecting(false);
          setSearch(null);
          setLap(undefined);
          const hits = res.recovery;
          setNotice([
            "Tracking complete.",
            res.association?.reid && `ReID matches · ${res.association.reid.reidentified}`,
            hits?.device && `RF-DETR · ${hits.device === "cuda" ? "GPU" : hits.fallback ? "CPU fallback" : "CPU"} · ${hits.confirmed ?? 0} confirmed`,
            res.bidirectional && `Bidirectional · ${res.bidirectional.accepted} recovered`,
          ].filter(Boolean).join("  /  "));
          seek(res.corrected_frame ?? reviewFrame(res, v.fps));
          setJob(undefined);
        } else if (update.status === "error" || update.status === "cancelled") {
          if (update.status === "error") setError(update.message);
          else setNotice("Canceled. Previous results were kept.");
          setJob(undefined);
        } else {
          setJob(update);
          timer = window.setTimeout(poll, 550);
        }
      } catch (e) {
        if (!stop) {
          setError((e as Error).message);
          setJob(undefined);
        }
      }
    }
    void poll();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [job?.id]);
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
    if ((next === "scale" || next === "finish") && (mode === "select" || mode === "review"))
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
      setActive(focus?.id ?? 0);
      if (result && (frame < result.start_frame || frame > savedEnd)) seek(result.start_frame);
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
      if (!window.confirm("Moving the start clears the current car boxes. Select cars again on the new start frame? Saved results will stay intact.")) return;
      setCars([]);
      setActive(0);
    }
    setError("");
    setNotice("");
    if (first !== start || last !== end) {
      setSearch(null);
      setCorrecting(false);
    }
    setStart(first);
    setEnd(last);
    seek(seekTo);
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
    const match = suggestions.find(contains);
    if (match) return pickSuggestion(match);
    const selected = frame === start && cars.find(contains);
    if (selected && selected.id !== active) return setActive(selected.id);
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
      setError("Choose a frame before the end of the range or extend the range.");
      return;
    }
    if (
      start !== frame &&
      (cars.length > 0 || ranged) &&
      !window.confirm(
        cars.length
          ? "Changing the start frame clears your selection. Select cars on this frame instead?"
          : "Move the start of the analysis range to this frame and select a car here?",
      )
    )
      return;

    const existing = start === frame ? cars : [];
    const picked = selectionTarget(existing, active, detected ? box : undefined);
    if (detected && picked) {
      setActive(picked.id);
      return;
    }
    const prior = correcting && start === frame && !existing.length ? result?.cars[0] : undefined;
    if (!picked && existing.length >= 6) {
      setError("You can select up to six cars.");
      return;
    }
    const id =
      picked?.id ?? prior?.id ??
      [1, 2, 3, 4, 5, 6].find((n) => !existing.some((c) => c.id === n))!;
    const w = Math.min(picked?.bbox[2] ?? 40, v.width),
      h = Math.min(picked?.bbox[3] ?? 28, v.height);
    const b: Car = {
      id,
      name: picked?.name ?? prior?.name ?? "Car " + String(id).padStart(2, "0"),
      bbox: box ?? [
        Math.max(0, Math.min(x - w / 2, v.width - w)),
        Math.max(0, Math.min(y - h / 2, v.height - h)),
        w,
        h,
      ],
    };
    if (existing.some(c => c.id !== id && sameCenter(c.bbox, b.bbox))) {
      setError("This car is already selected. Pick another car or choose a frame where they are separate.");
      return;
    }
    setCars(
      [...existing.filter((c) => c.id !== id), b].sort((a, b) => a.id - b.id),
    );
    if (start !== frame) setCorrecting(false);
    setStart(frame);
    setActive(id);
  }
  function resize(axis: 0 | 1, size: number) {
    if (!editing) return;
    const bbox: Car["bbox"] = [...editing.bbox];
    const side = axis === 0 ? v.width : v.height;
    const val = Math.max(4, Math.min(size, side));
    bbox[axis] = Math.max(
      0,
      Math.min(side - val, bbox[axis] + (bbox[axis + 2] - val) / 2),
    );
    bbox[axis + 2] = val;
    setCars(cars.map((c) => (c.id === active ? { ...c, bbox } : c)));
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
      !window.confirm(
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
  const findCars = () => task(async () => {
    const target = scanFrame;
    if (target !== frame) seek(target);
    setSearch(null);
    setFinding(true);
    try {
      const params = new URLSearchParams({
        frame: String(target), start_frame: String(start), end_frame: String(end), device: analysis.device,
      });
      const found = await api<SearchResult>(base + "/find?" + params, { method: "POST" });
      setSearch({ ...found, frame: target });
    } finally { setFinding(false); }
  });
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
        !window.confirm(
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
                learn_appearance: selected.length > 1 && options.learn_appearance,
                keep_prefix: keep,
              }),
        }),
      );
    });
  const storeCalibration = (candidate: Cal) =>
    api<Cal>(base + "/calibration" + (saved.points.length ? "" : "?auto_limits=true"), {
      method: "PUT",
      body: JSON.stringify(candidate),
    });
  const mappingNotice = (value: Cal) => value.drive_mask?.outer.length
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
    setNotice(saved.points.length ? "Calibration saved." : mappingNotice(value));
  };
  const lineOnly = mode === "finish" && !saved.points.length && !cal.points.length;
  const save = () => task(async () => {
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
    ["review", "Track Metric"],
  ];
  const k = mode === "finish" ? "finish" : "points";
  const calibrated = !!saved.points.length;
  const stepDone: Record<Mode, boolean> = {
    scale: calibrated || saved.finish.length === 2,
    finish: calibrated || saved.finish.length === 2,
    select: !!result,
    review: false,
  };
  const grid = !!v.grid && cal.use_grid !== false;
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
    setCal(old => ({ ...old, drive_mask: null }));
    if (result) setResult(await api<Result>(base + "/results"));
  };
  const openLimits = () => task(async () => {
    setLimitsView(await api<BirdProjection>(base + "/limits?detect=true"));
  });
  const calNames =
    mode === "finish"
      ? ["Point A", "Point B"]
      : ["Top left", "Top right", "Bottom right", "Bottom left"];
  const full = cal[k].length === calNames.length;
  const updated = useMemo(
    () => JSON.stringify(cal) !== JSON.stringify(saved),
    [cal, saved],
  );
  function openFinish() {
    if (busy || external) return;
    if (!calibrated || updated) {
      switchMode("finish");
      if (calibrated && updated) setNotice("Save or reset the current draft before using the overhead view.");
      return;
    }
    void task(async () => {
      try {
        setFinishView(result?.bird ?? await api<BirdProjection>(base + "/overhead"));
      } catch {
        switchMode("finish");
        setNotice("Overhead view unavailable. Mark the line on the camera image.");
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
          setError("Finish line saved. Reopen this recording to refresh lap times.");
          return;
        }
      }
      setNotice(points.length ? (result ? "Finish line saved. Lap times updated for all cars." : "Finish line saved.") : "Finish line cleared.");
    } finally {
      setBusy(false);
    }
  }
  // Map the track as soon as the floor tiles are found, so the driver sees it happen.
  const proposal = trackGrid.state.kind === "ready" ? trackGrid.edits?.cal : undefined;
  useEffect(() => {
    if (!proposal || autoMapped.current || job || external || proposal.finish.length === 1) return;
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
  }, [proposal]);
  useEffect(() => {
    if (!calibrated || updated) return;
    let live = true;
    setTrackBird(null);
    setMapFailed(false);
    api<BirdProjection>(base + "/overhead")
      .then((view) => live && setTrackBird(view))
      .catch(() => live && setMapFailed(true));
    return () => {
      live = false;
    };
  }, [saved]);
  // Look for cars as soon as a new video reaches the Cars step.
  useEffect(() => {
    if (mode !== "select" || autoFound.current || result || cars.length || search) return;
    if (checking || !device?.rf_detr || locked || playing || scanFrame >= end) return;
    autoFound.current = true;
    void findCars();
  }, [mode, device, locked, checking]);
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
  const fastestLap = useMemo(() => focus && bestLap(focus), [focus]);
  const shownLap = selectedLap ?? fastestLap;
  const shownRef = focus && shownLap ? { car: focus.id, lap: shownLap.lap_number } : undefined;
  const compare = useMemo(() => {
    const valid =
      compareRef &&
      result?.cars.some((c) => c.id === compareRef.car && c.laps.some((l) => l.lap_number === compareRef.lap)) &&
      !(compareRef.car === shownRef?.car && compareRef.lap === shownRef?.lap);
    return valid ? compareRef : result ? defaultComparison(result.cars, shownRef) : undefined;
  }, [compareRef, result, shownRef?.car, shownRef?.lap]);
  const toOverhead = useMemo(() => (result?.bird ? floorToOverhead(result.cars) : undefined), [result]);
  const marks = useMemo<Marks | undefined>(() => {
    const chrono = result?.chrono;
    const a = trace(chrono, shownRef),
      b = trace(chrono, compare);
    if (!toOverhead || !chrono?.path || !a || !b) return undefined;
    return {
      line: chrono.path.map((p) => toOverhead(p)),
      colors: gainColors(a, b),
      dots: a.brakes.map((x) => toOverhead(x.world)),
    };
  }, [toOverhead, result, shownRef?.car, shownRef?.lap, compare]);
  const showLap = useCallback((car: number, next?: Lap) => {
    focusCar(car);
    selectLap(next);
  }, [focusCar, selectLap]);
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
    setCars((current) => current.map((c) => (c.id === id ? { ...c, name } : c)));
  const trackSettings: TrackSettings = {
    grid: calibrated
      ? saved.tile_points?.length
        ? `50 cm tiles, ${saved.tile_points.length} corners matched`
        : "Measured from four marked corners"
      : "Not mapped yet",
    finish: saved.finish.length === 2 ? "Set. Lap times use it" : "Not set yet",
    limits: saved.drive_mask?.outer.length ? "On. Anything off the track is ignored" : "Ignore anything off the track",
    lens: v.lens ? "Correction is on" : "Straighten curved edges",
    onGrid: adjustGrid,
    onFinish: calibrated && !updated ? openFinish : () => switchMode("finish"),
    onLimits: calibrated && !updated ? openLimits : undefined,
    onLens: adjustGrid,
  };
  const searching = trackGrid.state.kind === "searching";
  const trackGuided =
    !job && mode === "scale" && !adjusting && (calibrated || trackGrid.state.kind !== "manual");
  const [showGrid, setShowGrid] = useState(true);
  const verified = useVerifiedGrid(v, saved, trackGuided && !updated && !searching);
  const gridEdits = trackGuided ? (showGrid ? verified : undefined) : autoScale ? trackGrid.edits : undefined;
  const overhead = calibrated && !searching ? result?.bird ?? trackBird : null;
  const scanFailed = trackGrid.state.kind === "manual" && trackGrid.state.message;
  const firstEnd = Math.min(v.frames - 1, start + Math.round(30 * v.fps));
  const rangeKind = end === v.frames - 1 ? "whole" : end === firstEnd ? "first" : "part";
  const pair = useMemo(() => !job && mode === "review" && result
    ? comparisonPair(result.chrono, result.cars, focus, shownLap, compare)
    : undefined, [job, mode, result, focus, shownLap, compare]);
  const player = (
    <RacePlayer
      onMedia={setMedia}
      playbackRate={rate}
      onRate={setRate}
      metric={!job && mode === "review" && !!result?.bird}
      gridPreview={!locked && !playing && gridEdits?.data.reference === frame ? gridEdits : undefined}
      finding={finding}
      suggestions={suggestions.map((s, i) => matches[i] ? null : s.bbox)}
      range={mode === "select" ? { start, end, change: changeRange } : undefined}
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
      result={result} video={v} frame={frame} focus={focus} selected={selectedLap}
      onCar={focusCar} onLap={selectLap}
      onFinish={locked ? undefined : openFinish}
    />
  );
  return (
    <>
      {renaming && nameTarget && (
        <CarNameDialog car={nameTarget} saved={savedName} save={saveName}
          close={() => setRenaming(false)} />
      )}
      {finishView && (
        <OverheadFinish
          view={finishView}
          car={result?.bird ? focus : undefined}
          hasLine={saved.finish.length === 2}
          onClose={() => setFinishView(null)}
          onCamera={() => { setFinishView(null); switchMode("finish"); }}
          onSave={saveOverheadFinish}
        />
      )}
      {limitsView && (
        <DriveMask view={limitsView} value={saved.drive_mask}
          onClose={() => setLimitsView(null)}
          onSave={async mask => {
            const value = await api<Cal>(base + "/calibration", {
              method: "PUT", body: JSON.stringify({ ...saved, drive_mask: mask }),
            });
            setSaved(value);
            setCal(value);
            setSearch(null);
            setNotice(mask ? "Track limits saved. Start tracking to use them." : "Track limits cleared.");
          }}
        />
      )}
      {inspection && (
        <GridInspector
          video={v}
          data={inspection}
          correction={cal.finish.length !== 1 && !(mode === "review" && updated)
            ? { cal: mode === "review" ? saved : cal, apply: applyTiles }
            : undefined}
          onClose={() => setInspection(null)}
        />
      )}
      <div className="command">
        <nav className="stepper" aria-label="Steps">
          {steps.map(([key, title], i) => {
            const current = key === mode || (mode === "finish" && key === "scale");
            const done = !current && stepDone[key];
            return (
              <button
                key={key}
                type="button"
                aria-current={current ? "step" : undefined}
                data-done={done || undefined}
                disabled={locked || (!result && key === "review")}
                onClick={() => {
                  if (key === "scale") setAdjusting(false);
                  switchMode(key);
                }}
              >
                <b>{done ? <Check size={14} strokeWidth={3} /> : i + 1}</b>
                {title}
                {key === "scale" && updated && <i title="Unsaved changes" />}
              </button>
            );
          })}
        </nav>
        <div className="push" />
        {calibrated && (
          <button className="fit-indicator track-limits-toggle" onClick={openLimits}
            disabled={locked || updated}
            title={updated ? "Save your calibration before editing limits" : "Detect or edit the track boundary and exclude obstacles"}>
            <Pentagon size={15} /> Track limits{saved.drive_mask?.outer.length ? " · On" : ""}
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
            {mode === "review" && result && (result.start_frame > 0 || savedEnd < v.frames - 1)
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
            mode, ranged, calibrated, changed: updated,
            longVideo: v.duration > 40,
            trackGuided,
            hasReplay: !!result,
            grid: trackGrid.state.kind,
            corners: cal.points.length,
            finishPoints: cal.finish.length,
            lineSaved: saved.finish.length === 2,
            lineChanged: updated && (cal.finish_reference !== saved.finish_reference ||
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
          title={"Following " + listNames(cars.length ? cars : result?.cars ?? [])}
          sub={
            Math.round(job.progress * 100) + "% done. Track Metric opens here when it finishes." +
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
          <div className="flow-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={Math.round(job.progress * 100)}>
            <i style={{ width: job.progress * 100 + "%" }} />
          </div>
        </FlowHead>
      )}
      {mode === "review" && !result?.bird && !calibrated && !result?.bird_error && !job && (
        <GridShortcut search={trackGrid} open={openGridSetup} disabled={locked} count={cal.points.length} />
      )}
      {mode === "review" && !result?.bird && (calibrated || result?.bird_error) && (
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
        <CalibrationStatus searching={searching} calibrated={calibrated}
          ready={!!overhead} failed={!searching && (!!scanFailed || (!overhead && mapFailed))}
          count={saved.tile_points?.length} />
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
            <button type="button" className="text-btn" onClick={() => setAdjusting(false)}>
              Back to the map
            </button>
          )}
        </FlowHead>
      )}
      {!job && mode === "select" && (
        <FlowHead
          title="Which cars do you want to follow?"
          sub={
            finding
              ? "Comparing nearby frames to locate cars on the track."
              : suggestions.length
                ? `We found ${suggestions.length} ${suggestions.length === 1 ? "car" : "cars"}. Pick yours and any rivals, then give them names.`
                : "Pick the cars to follow, then give them names."
          }
        />
      )}
      {job ? (
        <div className="desk">
          {result?.bird ?? trackBird ? (
            <TrackFromAbove view={result?.bird ?? trackBird} waiting="" note="Lap times appear when tracking finishes" />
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
              waiting={searching ? "Waiting for the floor scale" : mapFailed ? "Check the grid or mark four corners" : "Building the overhead view…"}
              note={verified?.changed ? "Save to update this view" : overhead && showGrid ? "50 cm grid" : undefined}
            >
              {overhead && showGrid && <FloorGrid view={overhead} />}
              {overhead && saved.drive_mask && <LimitsOutline view={overhead} value={saved.drive_mask} />}
            </TrackFromAbove>
          </div>
          <div className="flow-actions">
            {overhead && (
              <button type="button" className="text-btn" aria-pressed={showGrid}
                onClick={() => setShowGrid(!showGrid)}>{showGrid ? "Hide grid" : "Show grid"}</button>
            )}
            {verified && verified.data.reference !== frame && (
              <button type="button" className="text-btn" onClick={() => { setShowGrid(true); seek(verified.data.reference); }}>Show corners</button>
            )}
            {verified?.message && <span role="status">{verified.message}</span>}
            {verified?.changed && (
              <button type="button" className="text-btn" disabled={locked || verified.pending} onClick={verified.undo}>Undo</button>
            )}
            <button type="button" className="text-btn" disabled={locked || searching || verified?.pending || verified?.changed} onClick={scanAgain}>
              <RotateCcw size={15} /> Scan again
            </button>
            <button type="button" className="text-btn" disabled={locked || verified?.pending || verified?.changed} onClick={() => { if (searching) trackGrid.manual(); adjustGrid(); }}>
              <TrackMap size={15} /> {searching ? "Mark four corners" : "Adjust the grid"}
            </button>
            <button
              type="button"
              className="cta"
              disabled={!calibrated || locked || searching || verified?.pending}
              onClick={() => verified?.changed ? task(() => applyCalibration(verified.cal, true)) : switchMode(result ? "review" : "select")}
            >
              {verified?.pending ? "Checking grid…" : verified?.changed ? "Save grid" : result ? "Looks right, back to Track Metric" : "Looks right, choose cars"} <ChevronRight size={16} />
            </button>
          </div>
        </>
      ) : mode === "review" && focus && result?.bird ? (
        <div ref={replayPane}>
          <TrackMetric result={result} view={result.bird} car={focus} frame={frame}
            fps={v.fps} lap={shownLap} selected={selectedLap} seek={seek} onCar={focusCar}
            onLap={showLap} onInspect={inspectLap} onFinish={openFinish} locked={locked}>
            {player}
          </TrackMetric>
        </div>
      ) : (
        <div ref={replayPane} className="desk" data-scanning={mode === "select" && finding}>
          {player}
        {mode === "review" && focus && result ? (
          result.bird ? null : (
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
                retry={() => checking ? setNotice("Wait for the hardware check to finish.") : startJob("retry")}
                reselect={reselect}
                canReselect={frame < savedEnd}
              />
          )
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
            canFind={!locked && !checking && !!device?.rf_detr && !playing && scanFrame < end}
            onFind={findCars}
            pick={pickSuggestion}
            focus={(id) => {
              setActive(id);
              seek(start);
            }}
            rename={renameSelected}
            remove={(id) => {
              const rest = cars.filter((c) => c.id !== id);
              setCars(rest);
              setActive(rest[0]?.id ?? 0);
            }}
            range={
              <>
                <div className="segments" role="group" aria-label="How much of the video">
                  {v.duration > 40 && (
                    <button type="button" aria-pressed={rangeKind === "first"}
                      onClick={() => changeRange(start, firstEnd, frame)}>
                      First 30 s
                    </button>
                  )}
                  <button type="button" aria-pressed={rangeKind === "part"}
                    onClick={() => setNotice("Drag the ends of the bar under the video, or press I and O to mark the first and last frames.")}>
                    Choose part
                  </button>
                  <button type="button" aria-pressed={rangeKind === "whole"}
                    onClick={() => changeRange(start, v.frames - 1, frame)}>
                    Whole video
                  </button>
                </div>
                <small>
                  {stamp((end - start + 1) / v.fps)} from {stamp(start / v.fps)}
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
                    <button type="button" className="text-btn inline" onClick={() => switchMode("scale")}>
                      Map the track
                    </button>
                  </p>
                )}
                <button
                  className="cta fill"
                  disabled={!cars.length || start >= end || checking || locked}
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
              </>
            }
          />
        ) : (
          <fieldset className="pane tools" disabled={locked}>
            <div className="line">
              <h2>
                <Ruler size={18} />
                Calibrate
              </h2>
              <small>
                {autoScale && previewGrid
                  ? "Preview"
                  : updated
                    ? "Unsaved"
                    : calibrated || saved.finish.length ? "Saved" : "Not set"}
              </small>
            </div>
            <div className="segments">
              <button
                aria-pressed={mode === "scale"}
                onClick={() => switchMode("scale")}
              >
                <Ruler size={15} />
                Scale
              </button>
              <button
                aria-pressed={mode === "finish"}
                onClick={() => switchMode("finish")}
              >
                <Flag size={15} />
                Finish line
              </button>
            </div>
            {mode === "scale" && (
              <AutoTiles
                video={v}
                cal={cal}
                frame={frame}
                search={trackGrid}
                pause={() => setPlaying(false)}
                seek={seek}
                onApply={applyTiles}
              />
            )}
            {mode === "finish" && calibrated && !updated && (
              <button className="tf-open" type="button" onClick={openFinish}>
                <TrackMap size={16} /> Set on overhead map <ChevronRight size={15} />
              </button>
            )}
            {!autoScale && (
              <>
                {mode === "scale" && v.grid && (
                  <label className="toggle mini-grid">
                    <TrackMap size={15} />
                    Track grid · {v.grid[0]} × {v.grid[1]} tiles
                    <input
                      type="checkbox"
                      checked={grid}
                      onChange={(e) =>
                        setCal({
                          ...cal,
                          use_grid: e.target.checked,
                          tile_points: null,
                        })
                      }
                    />
                  </label>
                )}
                <p>
                  {mode === "scale"
                    ? grid
                      ? "Uses 50 cm tile seams across the track. Switch off to use the four corners or mark your own grid."
                      : tiles
                        ? full
                          ? "Check the tile counts across and down before saving."
                          : "Mark a rectangle clockwise from the top left. Count the 50 cm tiles along each side."
                        : "Mark the corners of a rectangle on the track and enter its actual dimensions."
                    : "Mark a line across one lane. Two passes in the same direction define a lap. With a fixed camera you can save this line without setting a scale."}
                </p>
                {mode === "scale" && !full && (
                  <div className="grid-next" role="status">
                    <b>{cal.points.length + 1} / 4</b>
                    Click the {calNames[cal.points.length].toLowerCase()} corner
                  </div>
                )}
                <div className="steps">
                  {calNames.map((name, i) => (
                    <div
                      key={name}
                      data-step={
                        i < cal[k].length
                          ? "done"
                          : i === cal[k].length
                            ? "target"
                            : "wait"
                      }
                    >
                      <b>{i < cal[k].length ? <Check size={14} /> : i + 1}</b>
                      {name}
                    </div>
                  ))}
                </div>
                <div className="actions">
                  <button
                    disabled={!cal[k].length}
                    onClick={() =>
                      setCal({
                        ...cal,
                        [k]: cal[k].slice(0, -1),
                        ...(k === "points"
                          ? { use_grid: false, tile_points: null }
                          : {}),
                      })
                    }
                  >
                    <Undo2 size={14} />
                    Undo
                  </button>
                  <button
                    disabled={!cal[k].length}
                    onClick={() =>
                      setCal({
                        ...cal,
                        [k]: [],
                        ...(k === "points"
                          ? { use_grid: false, tile_points: null }
                          : {}),
                      })
                    }
                  >
                    <Trash2 size={14} />
                    {mode === "scale" ? "Clear corners" : "Clear line"}
                  </button>
                </div>
                {mode === "scale" ? (
                  <>
                    <div className="segments dimension-mode">
                      <button aria-pressed={tiles} onClick={() => setTiles(true)}>
                        Mini-Z · 50 cm
                      </button>
                      <button aria-pressed={!tiles} onClick={() => setTiles(false)}>
                        Custom size
                      </button>
                    </div>
                    <div className="pair">
                      {(["width", "height"] as const).map((key) => (
                        <label key={key}>
                          {tiles
                            ? key === "width"
                              ? "Columns"
                              : "Rows"
                            : key === "width"
                              ? "Width"
                              : "Height"}
                          <div>
                            <input
                              type="number"
                              min={tiles ? 1 : 0.001}
                              step={tiles ? 1 : 0.01}
                              value={cal[key] ? cal[key] * (tiles ? 2 : 1) : ""}
                              onChange={(e) =>
                                setCal({
                                  ...cal,
                                  use_grid: false,
                                  tile_points: null,
                                  [key]: +e.target.value / (tiles ? 2 : 1),
                                })
                              }
                            />
                            <small>{tiles ? "tiles" : "m"}</small>
                          </div>
                        </label>
                      ))}
                    </div>
                    {tiles && (
                      <small className="tile-size">
                        {grid && v.grid
                          ? "Track ≈ " +
                            v.grid[0] / 2 +
                            " × " +
                            v.grid[1] / 2 +
                            " m · "
                          : ""}
                        Selection {+cal.width.toFixed(3)} × {+cal.height.toFixed(3)}{" "}
                        m
                      </small>
                    )}
                  </>
                ) : (
                  cal.points.length !== 4 && (
                    <button
                      className="text-btn"
                      onClick={() => switchMode("scale")}
                    >
                      {lineOnly ? "Add a scale for speed" : "Complete the scale"} <ArrowRight size={14} />
                    </button>
                  )
                )}
                {mode === "scale" && (grid || cal.tile_points?.length) && full && (
                  <button
                    type="button"
                    className="tf-open"
                    disabled={locked}
                    onClick={() => inspect(cal)}
                  >
                    <TrackMap size={16} /> Inspect calibration{" "}
                    <ChevronRight size={15} />
                  </button>
                )}
                {mode === "scale" && grid && full && (
                  <TileFit
                    fromGrid
                    video={v}
                    cal={cal}
                    onApply={applyTiles}
                    locked={locked || cal.finish.length === 1}
                  />
                )}
                {mode === "scale" && fit && !updated && (
                  <div className="fit-report">
                    <div className="line">
                      <b>{fitMode}</b>
                      <span>
                        {fit.used}/{fit.points} points
                      </span>
                    </div>
                    <p>
                      {fit.method === "radial" ? (
                        <>
                          Radial correction reduced the grid error from{" "}
                          {fit.flat_rms_cm.toFixed(2)} to{" "}
                          <b>{fit.rms_cm.toFixed(2)} cm</b>.
                        </>
                      ) : (
                        <>
                          Grid error <b>{fit.rms_cm.toFixed(2)} cm</b>.{" "}
                          {fit.method === "grid"
                            ? "Extra lens correction did not reliably improve the fit."
                            : "Using the uploaded lens profile."}
                        </>
                      )}
                    </p>
                    <small>
                      Leave-one-out RMS on tile seams, independent of car tracking.
                    </small>
                  </div>
                )}
                {mode === "scale" && tiles && !grid && full && (
                  <>
                    <TileFit
                      video={v}
                      cal={cal}
                      onApply={applyTiles}
                      locked={locked || cal.finish.length === 1}
                    />
                    {cal.tile_points && (
                      <button
                        className="text-btn"
                        onClick={() => setCal({ ...cal, tile_points: null })}
                      >
                        <RotateCcw size={14} />
                        Use four corners only
                      </button>
                    )}
                  </>
                )}
                {full && !grid && !cal.tile_points && (
                  <p>
                    Click the video to start a new{" "}
                    {mode === "scale" ? "rectangle" : "finish line"}.
                  </p>
                )}
                <LensPanel video={v} task={task} reload={reloadLens} />
                <div className="flex-end">
                  <div className="line">
                    <small>
                      Corners {cal.points.length}/4 · Line {cal.finish.length}/2
                    </small>
                    <button
                      className="text-btn"
                      disabled={!updated}
                      onClick={() => setCal(saved)}
                    >
                      <RotateCcw size={14} />
                      Reset
                    </button>
                  </div>
                  <button
                    className="cta fill"
                    disabled={
                      !updated ||
                      (!lineOnly && cal.points.length !== 4) ||
                      cal.finish.length === 1 ||
                      cal.width <= 0 ||
                      cal.height <= 0
                    }
                    onClick={save}
                  >
                    <Check size={18} />
                    {lineOnly ? "Save finish line" : calibrated ? "Save calibration" : "Map my track"}
                  </button>
                </div>
              </>
            )}
            {mode === "scale" && !calibrated && (
              <div className="no-tiles">
                <b>No tiles on your track?</b>
                <p>Measure a rectangle on the floor and enter its size instead. Or skip this and get lap times without speed.</p>
                <div className="actions">
                  <button type="button" onClick={() => setTiles(false)}>Enter a size</button>
                  <button type="button" onClick={() => switchMode("select")}>Skip, laps only</button>
                </div>
              </div>
            )}
          </fieldset>
        )}
        </div>
      )}
      {pair && result ? (
        <Suspense fallback={<p>Loading lap analysis…</p>}>
          <LapAnalysis pair={pair} cars={result.cars} video={v} media={media} frame={frame}
            playing={playing} onPlaying={setPlaying} rate={rate} setRate={setRate}
            onInspect={inspectLap} onLap={showLap} onCompare={setCompare}>
            <TimingActions base={base} locked={locked} onGrid={adjustGrid}
              onFinish={openFinish} onLimits={calibrated && !updated ? openLimits : undefined} />
          </LapAnalysis>
        </Suspense>
      ) : !job && mode === "review" && focus && result && (
        <TimingDesk
          result={result}
          base={base}
          focus={focus}
          shown={shownLap}
          selected={selectedLap}
          compare={compare}
          frame={frame}
          locked={locked}
          onLap={showLap}
          onInspect={inspectLap}
          onCompare={setCompare}
          onFinish={openFinish}
          onLimits={calibrated && !updated ? openLimits : undefined}
          onGrid={adjustGrid}
        />
      )}
      {!job && mode === "review" && focus && result && !result.bird && result.calibration && records}
      <SessionDetails collapsed={!!pair}>
        {mode === "review" && focus && (
          <RaceCharts
            lap={selectedLap}
            onLap={selectLap}
            car={focus}
            fps={v.fps}
            frame={frame}
            seek={seek}
            onCalibrate={locked ? undefined : () => switchMode("scale")}
          />
        )}
        {!job && mode === "review" && focus && result && (
          <RaceTabs
            frame={frame}
            onInspect={inspectLap}
            onShowFrame={showFrame}
            result={result}
            focus={focus}
            shown={shownLap}
            compare={compare}
            onCar={focusCar}
            onLap={showLap}
          />
        )}
      </SessionDetails>
      {!job && mode === "review" && focus && result?.bird && (
        <details className="more-data">
          <summary>
            <ChevronRight size={16} /> More data <small>Map export, lap comparison, tracking quality, frame data</small>
          </summary>
          <div className="tm-detail-map">
            <BirdView
              onFinish={locked ? undefined : openFinish}
              lap={selectedLap}
              car={focus}
              cars={result.cars}
              view={result.bird}
              fps={v.fps}
              frame={frame}
              seek={seek}
              marks={marks}
            />
          </div>
          <div className="desk dual-review">
        {mode === "review" && focus && result?.bird && (
          <LapTiming
            car={focus} frame={frame} fps={v.fps} selected={selectedLap}
            hasFinish={result.bird.finish.length === 2}
            onSelect={selectLap} onFinish={openFinish}
            locked={locked}
          />
        )}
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
            retry={() => checking ? setNotice("Wait for the hardware check to finish.") : startJob("retry")}
            reselect={reselect}
            canReselect={frame < savedEnd}
          />
          </div>
          {result.calibration && records}
        </details>
      )}
      {prefs.technical && <footer className="foot">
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
                    : result?.engine === "joint" ? "Multiple cars" : "",
                  result?.recovery?.device && `RF-DETR · ${result.recovery.device === "cuda" ? "GPU" : result.recovery.fallback ? "CPU fallback" : "CPU"} · ${result.recovery.confirmed ?? 0} confirmed`,
                  result?.bidirectional && `Bidirectional · ${result.bidirectional.accepted} recovered`,
                  result?.limits_applied && "Limits applied",
                ].filter(Boolean).join("   /   ") || "Gray marks insufficient speed data. Gaps indicate missing positions."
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
      </footer>}
    </>
  );
}
function listNames(cars: { name: string }[]) {
  const names = cars.map((c) => c.name);
  return names.length <= 1
    ? names[0] ?? "your cars"
    : names.slice(0, -1).join(", ") + " and " + names.at(-1);
}
