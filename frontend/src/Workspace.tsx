import { reviewFrame, trackingNotice } from "./analysis/outcome";
import { effectiveEngine } from "./analysis/engine";
import { useRecordingPlayback } from "./replay/useRecordingPlayback";
import TechnicalFooter from "./flow/TechnicalFooter";
import RangePresets from "./analysis/RangePresets";
import { calibrationFrame, type Mode } from "./flow/navigation";
import { useCarDetection } from "./analysis/useCarDetection";
import { useCarSelection } from "./analysis/useCarSelection";
import { useAnalysisRange } from "./analysis/useAnalysisRange";
import { useWorkspaceNavigation } from "./flow/useWorkspaceNavigation";
import { useTrackingJob } from "./analysis/useTrackingJob";
import type { TrackingAction } from "./analysis/trackingRequest";
import {
  SelectionActions,
  TrackingProgress,
} from "./analysis/TrackingControls";

import { recordingSession } from "./analysis/workbench/session";
import { tr } from "./locale/Language";
import { inspectGrid } from "./calibration/useGridEdits";
import { useVerifiedGrid } from "./calibration/VerifiedGrid";
import GuidedGrid from "./calibration/GuidedGrid";
import { ManualCalibration } from "./calibration/CalibrationStatus";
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
  ArrowLeft,
  RotateCcw,
  Pentagon,
  Check,
  LoaderCircle,
  X,
  Monitor,
  CheckCircle2,
  ChevronRight,
  AlertCircle,
  Map as TrackMap,
} from "lucide-react";
import { clipRange } from "./activity/model";
import {
  captureDraft,
  selectionChanged,
  type Draft,
} from "./library/drafts";
import type {
  Video,
  Cal,
  Car,
  Point,
} from "./types";
import RacePlayer from "./replay/RacePlayer";
import { placeSelection, type Suggestion } from "./analysis/selection";
import DriveMask, { type DriveMaskData } from "./calibration/DriveMask";
import { useReportRefresh } from "./calibration/useReportRefresh";
const OverheadFinish = lazy(() => import("./calibration/OverheadFinish"));
import { useCalibration } from "./calibration/useCalibration";
import { useBackfillLimits } from "./calibration/useBackfillLimits";
import { addMark } from "./calibration/marks";
import { useFinishLine } from "./calibration/useFinishLine";
import type { BirdProjection } from "./types";
import { GridShortcut } from "./calibration/AutoTiles";

const GridInspector = lazy(() => import("./calibration/GridInspector"));
import MonitorPanel from "./replay/MonitorPanel";
const CarNameDialog = lazy(() => import("./analysis/CarNameDialog"));
import CarRecords from "./replay/CarRecords";

import { QuickGuide, SessionGuide, useGuide } from "./guide/QuickGuide";
import Settings, {
  type StudioSettings,
  type TrackSettings,
} from "./flow/Settings";
import { usePreferences } from "./flow/preferences";
import { CarPicker, FinishWhileTracking, TrackFromAbove } from "./flow/Flow";
import { TimingActions } from "./replay/TimingActions";

import { setupChanged, tracksChanged, type EditorState } from "./library/recording";
import CalibrationPanel from "./calibration/CalibrationPanel";
const ReviewDetails = lazy(() => import("./replay/ReviewDetails"));
const AnalysisDesk = lazy(() => import("./analysis/workbench/AnalysisDesk"));
const confirmAction = (message: string) => window.confirm(tr(message));

const draftWarning = "The saved setup or tracks changed. Your draft could not be restored.";

export default function Workspace({
  showActivities,
  openRecording,
  initial,
  guide,
  drafts,
  settings,
  onLock,
  external,
  settingsOpen,
}: {
  initial: EditorState;
  showActivities: () => void;
  openRecording: (id: string) => void;
  guide: ReturnType<typeof useGuide>;
  drafts: Map<string, Draft>;
  settings: StudioSettings;
  onLock: (busy: boolean) => void;
  external: boolean;
  settingsOpen: boolean;
}) {
  const prefs = usePreferences();
  const autoMapped = useRef(false);
  const rescan = useRef(false);
  const [v, setVideo] = useState(initial.video);
  const { draft, source, sources } = initial;
  const [error, setError] = useState(""), [busy, setBusy] = useState(false);
  const reports = useReportRefresh(initial);
  const { setup, result, revision, stale, refreshReport, renameResult, completeReport } = reports;
  const { job, submit, cancel, pendingReport, retryReport } = useTrackingJob(initial, setup, busy, {
    failed: (message) => setError(message),
    cancelled: () => setNotice("Canceled. Previous results were kept."),
    complete: showCompleted,
  });
  const reportIssue = pendingReport ?? stale;
  const reportStale = !!reportIssue;
  const { mode, returnTo, editing, edit, report, step } =
    useWorkspaceNavigation(initial, !!result);
  function openAnalysis(step?: "review") {
    cancelScan();
    cancelBox();
    setPlaying(false);
    report(step);
  }
  const {
    frame, setFrame, playing, setPlaying, rate, setRate, seek, reviewCompleted,
    focus, focusCar, selectedLap, clearLap, selectLap, showLap, inspectLap,
  } = useRecordingPlayback(initial, result, mode === "review");
  const {
    cars, active, boxTool, redraw, beginBox, cancelBox, removeCar, renameSelected,
    syncSavedName, restoreCars, clearCars, focusSelection, acceptSelection,
  } = useCarSelection(initial, result);
  const {
    start,
    end,
    correcting,
    setSelectionStart,
    changeRange: editRange,
    resetRange,
    savedEnd,
    ranged,
    scanFrame,
    awayFromStart,
    resume,
    details: rangeDetails,
  } = useAnalysisRange(initial, v, result, frame, cars);
  const mapping = editing && mode === "scale" && !job && !external && !reportStale;
  const calibration = useCalibration(initial, v, reports, start, mode, mapping);
  const {
    saved,
    cal,
    tiles,
    setTiles,
    setCal,
    trackGrid,
    autoScale,
    previewGrid,
    calibrated,
    updated,
    adjusting,
    setAdjusting,
    trackBird,
    inspection,
    setInspection,
    storeCalibration,
    mappingNotice,
  } = calibration;
  useEffect(() => {
    const next = captureDraft(v, result, setup, {
      start,
      end,
      cars,
      active,
      correcting,
      tiles,
      cal,
      mode,
      returnTo,
    });
    if (next) drafts.set(source.key, next);
    else drafts.delete(source.key);
  }, [
    drafts,
    source.key,
    v,
    result,
    setup,
    start,
    end,
    cars,
    active,
    correcting,
    tiles,
    cal,
    mode,
    returnTo,
  ]);
  const [limitsView, setLimitsView] = useState<BirdProjection | null>(null);
  const { options, info: device, error: probeError } = settings;
  const checking = !device && !probeError;
  const analysis = effectiveEngine(options, device);
  const canScan = !checking && (analysis.rf_detr || analysis.bidirectional);
  const [notice, setNotice] = useState(
    initial.draftRejected ? draftWarning : draft ? "Restored your setup from this session." : "",
  );
  const [nameTarget, setNameTarget] = useState<Car>();
  const { finishView, setFinishView, openFinish, saveOverheadFinish } =
    useFinishLine({
      calibration,
      result,
      busy,
      external,
      job: !!job,
      task,
      switchMode,
      setNotice,
      setBusy,
      clearLap,
      openAnalysis,
    });
  const checkingLimits = useBackfillLimits(
    v,
    calibration,
    !!job || external || busy || !!nameTarget || !!limitsView || !!finishView || reportStale,
  );
  const {
    scanned,
    suggestions,
    matches,
    canFind,
    finding,
    pending: selecting,
    checkSuggestion,
    findCars,
    locked,
    cancelScan,
    clearScan,
    retainScanAt,
  } = useCarDetection({
    source,
    setup,
    invalidateSetup: reports.invalidateSetup,
    frame,
    start,
    end,
    scanFrame,
    cars,
    result,
    editing: editing && !reportStale,
    mode,
    playing,
    checking: checking || checkingLimits,
    device,
    engine: analysis.device,
    blocked: !!job || busy || external,
    drawing: !!boxTool,
    seek,
    setError,
    setNotice,
  });
  useEffect(() => {
    if (!boxTool) return;
    if (mode !== "select" || playing || locked || frame !== boxTool.frame) {
      cancelBox();
      return;
    }
    const cancel = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        cancelBox();
        setError("");
      }
    };
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [boxTool, mode, frame, playing, locked]);
  function openName() {
    setPlaying(false);
    setNameTarget(focus);
  }
  async function saveName(name: string) {
    if (!nameTarget) return;
    await renameResult(nameTarget.id, name);
    syncSavedName(nameTarget.id, nameTarget.name, name);
  }
  useEffect(() => {
    if (!notice) return;
    const tid = setTimeout(() => setNotice(""), 4700);
    return () => clearTimeout(tid);
  }, [notice]);
  useEffect(() => {
    if (external || guide.open) setPlaying(false);
  }, [external, guide.open]);
  useEffect(() => {
    onLock(!!job || busy || selecting);
  }, [job, busy, selecting]);
  function showCompleted(res: NonNullable<EditorState["result"]>) {
    completeReport(res);
    openAnalysis("review");
    restoreCars(res);
    const { first, last } = clipRange(v, res);
    resetRange(first, last);
    clearScan();
    reviewCompleted(res);
    setNotice(trackingNotice(res));
  }
  async function task(fn: () => Promise<void>) {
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
  }
  function switchMode(next: Exclude<Mode, "review">) {
    clearLap();
    setError("");
    setNotice("");
    setPlaying(false);
    edit(next);
    const reference = calibrationFrame(next, cal, previewGrid?.reference);
    if (reference !== undefined) seek(reference);
    if (next === "select" && (cars.length || ranged)) seek(start);
  }
  function leaveCalibration() {
    if (returnTo === "select") return switchMode("select");
    openAnalysis("review");
  }
  function leaveReport(next: Mode, position: number) {
    setAdjusting(false);
    if (next === "finish") {
      seek(position);
      return openFinish();
    }
    if (next !== "review") return switchMode(next);
    if (!result) return switchMode(calibrated ? "select" : "scale");
    edit("review");
    seek(position);
  }
  function openGridSetup() {
    switchMode("scale");
    if (previewGrid && cal.finish.length !== 1) trackGrid.review();
    else if (trackGrid.state.kind === "searching") trackGrid.manual();
  }
  function changeRange(first: number, last: number, seekTo: number) {
    if (locked) return;
    const status = editRange(first, last, () => confirmAction(
      "Moving the start clears the current car boxes. Select cars again on the new start frame? Saved results will stay intact.",
    ));
    if (status === "rejected") return;
    if (status === "cleared") clearCars();
    else cancelBox();
    setError("");
    setNotice("");
    if (status !== "unchanged") clearScan();
    seek(seekTo);
  }
  function drawCar(id?: number) {
    if (job || busy || external) return;
    // The worker may finish its current scan. Ignore its answer once the
    // driver has switched to manual selection.
    cancelScan(true);
    setError("");
    setNotice("");
    seek(scanFrame);
    beginBox(scanFrame, id);
    replayPane.current
      ?.querySelector(".rp-view")
      ?.scrollIntoView({ block: "nearest" });
  }
  function click([x, y]: Point) {
    if (autoScale) return;
    setError("");
    setNotice("");
    if (mode === "scale" || mode === "finish") {
      const next = addMark(cal, mode, frame, [x, y]);
      if (next.value) setCal(next.value);
      else {
        seek(next.seek);
        setNotice(
          "Back on the first calibration frame. Mark the remaining points here.",
        );
      }
      return;
    }
    const contains = ({ bbox: [a, b, w, h] }: Pick<Car, "bbox">) =>
      x >= a && x <= a + w && y >= b && y <= b + h;
    const selected = frame === start && cars.find(contains);
    if (selected && !redraw) {
      focusSelection(selected.id);
      return;
    }
    const match = !boxTool && suggestions.find(contains);
    if (match) return pickSuggestion(match);
    place(x, y);
  }
  function pickSuggestion(suggestion: Suggestion) {
    void checkSuggestion(suggestion, () => place(suggestion.x, suggestion.y, suggestion.bbox, true));
  }
  function place(x: number, y: number, box?: Car["bbox"], detected = false) {
    if (mode !== "select" || locked || playing) return;
    setError("");
    setNotice("");
    if (frame < rangeDetails.first || frame > rangeDetails.last) {
      setError("Choose a frame within this run.");
      return;
    }
    if (frame >= end) {
      setError(
        "Choose a frame before the end of the range or extend the range.",
      );
      return;
    }
    const sameFrame = start === frame;
    if (
      awayFromStart &&
      !confirmAction(
        cars.length
          ? "Changing the start frame clears your selection. Select cars on this frame instead?"
          : "Move the start of the analysis range to this frame and select a car here?",
      )
    )
      return;

    const next = placeSelection({
      video: v, cars, sameFrame, redraw, x, y, box, detected,
      prior: correcting ? result?.cars[0] : undefined,
    });
    if (!next.cars) return setError(next.error);
    acceptSelection(next);
    if (!sameFrame) retainScanAt(frame);
    setSelectionStart(frame);
  }
  function reselect() {
    if (!result || locked || frame >= savedEnd) return;
    if (
      selectionChanged(v, result, { start, end, cars, correcting }) &&
      !confirmAction(
        "Discard pending selections and reselect the car on this frame? Saved tracks will stay intact.",
      )
    )
      return;
    setPlaying(false);
    setError("");
    setNotice("");
    resetRange(frame, savedEnd, result.cars.length === 1);
    clearScan();
    clearCars();
    clearLap();
    edit("select");
  }
  const startJob = (action: TrackingAction) =>
    task(() => submit(action, {
      analysis, learnAppearance: options.learn_appearance,
      result, cars, start, end, savedEnd, correcting,
    }, confirmAction));
  const applyCalibration = async (candidate: Cal, stay = false) => {
    const { data: value, refreshed } = await storeCalibration(candidate);
    trackGrid.manual();
    clearScan();
    if (
      refreshed &&
      !refreshed.cars
        .find((c) => c.id === focus?.id)
        ?.samples.some((s) => s.frame === frame && s.g_total != null)
    )
      seek(reviewFrame(refreshed, v.fps));
    setAdjusting(false);
    if (!stay) leaveCalibration();
    setNotice(
      saved.points.length ? "Calibration saved." : mappingNotice(value),
    );
  };
  const lineOnly =
    mode === "finish" && !saved.points.length && !cal.points.length;
  const save = () =>
    task(async () => {
      if (!lineOnly) return applyCalibration(cal);
      const { data: { finish } } = await calibration.saveTiming();
      leaveCalibration();
      setNotice(finish.length ? "Finish line saved." : "Finish line cleared.");
    });
  const inspect = (candidate: Cal) =>
    task(async () => setInspection(await inspectGrid(source, candidate)));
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
  function applyLens(video: Video) {
    setVideo(video);
    trackGrid.manual();
    clearScan();
  }
  async function saveLimits(mask: DriveMaskData | null) {
    setBusy(true);
    try {
      const { refreshed } = await calibration.saveLimits(mask);
      clearScan();
      if (result && !refreshed) return;
      setNotice(
        mask
          ? "Track limits saved. Start tracking to use them."
          : "Track limits cleared.",
      );
    } finally {
      setBusy(false);
    }
  }
  const openLimits = () =>
    task(async () => {
      setLimitsView(await source.request<BirdProjection>("/limits?detect=true"));
    });
  const sessionData = useMemo(() => {
    if (editing || reportStale) return null;
    return recordingSession(
      { ...v, calibration: calibrated ? saved : null },
      result,
    );
  }, [editing, reportStale, v, result, calibrated, saved]);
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
      const { data: value } = await storeCalibration(proposal);
      setTiles(true);
      trackGrid.manual();
      if (mode === "scale") seek(value.reference ?? 0);
      setNotice(mappingNotice(value));
    });
  }, [proposal, mapping]);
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
  const replayPane = useRef<HTMLDivElement>(null);
  const showFrame = useCallback(() => {
    replayPane.current?.scrollIntoView({ block: "center" });
  }, []);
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
    source,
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
  const backToRuns = (
    <button
      className="backToRuns"
      disabled={locked}
      autoFocus={reportIssue === "setup" || reportIssue === "changed"}
      onClick={showActivities}
    >
      <ArrowLeft size={18} strokeWidth={2.4} aria-hidden="true" />
      Back to runs
    </button>
  );
  // Keep dialogs opened during retry mounted until the driver closes them.
  const reportDialog = !editing && (settingsOpen || guide.open);
  if ((reportStale || reportDialog) && !job && !finishView && !limitsView && !inspection) {
    return (
      <>
        {reportStale && (
          <section className="banner warn report-refresh" role="alert">
            {reportIssue !== "failed" ? (
              <span>{reportIssue === "setup" ? setupChanged : tracksChanged}</span>
            ) : (
              <>
                <span>{pendingReport
                  ? "Tracking finished. The report could not be opened."
                  : "Changes saved. The report could not be refreshed."}</span>
                <button
                  type="button"
                  className="cta"
                  disabled={locked}
                  onClick={() => task(async () => { await (pendingReport ? retryReport() : refreshReport()); })}
                >
                  Refresh report
                </button>
              </>
            )}
            {backToRuns}
          </section>
        )}
        {settingsOpen && <Settings {...settings} locked={locked} />}
        {guide.open && (
          <QuickGuide guide={guide} initial="Run analysis" choose={showActivities} />
        )}
      </>
    );
  }
  const finishDialog = finishView && (
    <OverheadFinish
      view={finishView}
      car={result?.bird ? focus : undefined}
      cars={result?.bird === finishView ? result.cars : undefined}
      hasLine={saved.finish.length === 2}
      onClose={() => setFinishView(null)}
      onCamera={() => {
        setFinishView(null);
        switchMode("finish");
      }}
      onSave={saveOverheadFinish}
    />
  );
  const warning = !!error || notice === draftWarning;
  const banner = (error || notice) && (
    <div className={"banner " + (warning ? "warn" : "")} role={warning ? "alert" : "status"}>
      {warning ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
      {error || notice}
      <button aria-label="Dismiss" onClick={() => { setError(""); setNotice(""); }}>
        <X size={17} />
      </button>
    </div>
  );
  if (sessionData) {
    return (
      <Suspense fallback={<p>Opening report…</p>}>
        {notice === draftWarning && banner}
        <AnalysisDesk
          // The iframe reads its report once. Keep it mounted on cancel.
          key={revision}
          blocked={busy || !!finishView}
          historyKey={source.key}
          data={sessionData}
          library={sources}
          onActivities={showActivities}
          choose={openRecording}
          exit={leaveReport}
        />
        <Suspense fallback={null}>{finishDialog}</Suspense>
      </Suspense>
    );
  }
  const analysisRange = { start, end, details: rangeDetails, change: changeRange };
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
      suggestions={suggestions.map((s, i) => (matches[i] ? null : s.bbox))}
      range={mode === "select" ? analysisRange : undefined}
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
  function renderPanel() {
    if (mode === "review" && focus && result)
      return (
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
          savedEnd={savedEnd}
        />
      );
    if (mode === "select")
      return (
        <CarPicker
          video={v}
          frame={frame}
          imageFrame={start}
          cars={cars}
          suggestions={suggestions}
          matches={matches}
          finding={finding}
          pending={selecting}
          scanned={scanned}
          canFind={canFind}
          onFind={findCars}
          pick={pickSuggestion}
          redraw={drawCar}
          focus={(id) => {
            focusSelection(id);
            seek(start);
          }}
          rename={renameSelected}
          remove={(id) => {
            setError("");
            if (correcting && cars.some((car) => car.reportId === id)) resetRange(start, end);
            removeCar(id);
          }}
          range={
            <RangePresets
              range={analysisRange}
              fps={v.fps}
              setNotice={setNotice}
            />
          }
          footer={
            <>
              {result && !cars.length && (
                <button
                  type="button"
                  className="text-btn"
                  onClick={() => {
                    resetRange(result.start_frame, savedEnd);
                    clearScan();
                    restoreCars(result);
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
      );
    return (
      <CalibrationPanel
        pause={() => setPlaying(false)}
        {...{
          v,
          mode,
          frame,
          calibration,
          fit,
          fitMode,
          locked,
          lineOnly,
          switchMode,
          seek,
          inspect,
          applyTiles,
          openFinish,
          task,
          applyLens,
          save,
        }}
      />
    );
  }

  function renderDesk() {
    // Keep progress and cancellation available while the job replaces a stale preview.
    if (job && reportStale) return null;
    if (job)
      return (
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
      );
    if (trackGuided)
      return (
        <GuidedGrid
          {...{
            calibration,
            overhead,
            verified,
            frame,
            locked,
            showGrid,
            setShowGrid,
            seek,
            scanAgain,
            adjustGrid,
          }}
          saveGrid={(candidate) =>
            task(() => applyCalibration(candidate, true))
          }
          returnToReport={returnTo === "review"}
          proceed={leaveCalibration}
        >
          {player}
        </GuidedGrid>
      );
    return (
      <div
        ref={replayPane}
        className="desk"
        data-scanning={mode === "select" && finding}
      >
        {player}

        {renderPanel()}
      </div>
    );
  }

  return (
    <>
      <Suspense fallback={<p>Loading session…</p>}>
        {nameTarget && (
          <CarNameDialog
            car={nameTarget}
            save={saveName}
            close={() => setNameTarget(undefined)}
          />
        )}
        {finishDialog}
        {limitsView && (
          <DriveMask
            view={limitsView}
            value={saved.drive_mask}
            onClose={() => setLimitsView(null)}
            onSave={saveLimits}
          />
        )}
        {inspection && (
          <GridInspector
            editor={source}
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
                ref={current ? step : undefined}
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
        {backToRuns}
        {result && mode === "review" && (
          <TimingActions
            cars={result.cars}
            fps={v.fps}
            base={source.base}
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
        <Settings {...settings} track={trackSettings} locked={locked} />
      )}
      {(guide.open || guide.following) && (
        <SessionGuide
          guide={guide}
          locked={locked}
          progress={{
            mode,
            ranged: rangeDetails.kind !== "whole",
            clipped: rangeDetails.clipped,
            calibrated,
            changed: updated,
            longVideo: rangeDetails.firstEnd !== undefined,
            trackGuided,
            returnToReport: returnTo === "review",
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
          track={leaveCalibration}
        />
      )}
      {busy && !job && !finding && (
        <div className="banner" role="status">
          <LoaderCircle className="spin" size={15} />
          Working…
        </div>
      )}
      {banner}
      {job && (
        <TrackingProgress
          job={job}
          cars={cars.length ? cars : (result?.cars ?? [])}
          technical={prefs.technical}
          cancel={() => task(cancel)}
        />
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
      {!job && (mode === "scale" || mode === "finish") && !trackGuided && (
        <ManualCalibration
          mode={mode}
          calibrated={calibrated}
          adjusting={adjusting}
          back={() => setAdjusting(false)}
        />
      )}
      {!job && mode === "select" && (
        <SelectionActions
          {...{ finding, awayFromStart, start, end, resume }}
          count={cars.length}
          redraw={redraw?.name}
          drawing={!!boxTool}
          canAdd={!busy && !external && scanFrame < end}
          canTrack={!checking && !checkingLimits && !locked}
          cancel={() => {
            cancelBox();
            setError("");
          }}
          add={() => drawCar()}
          track={() => startJob("track")}
        />
      )}
      {renderDesk()}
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
        <TechnicalFooter
          mode={mode}
          result={result}
          video={v}
          fitMode={fitMode}
          searching={trackGrid.state.kind === "searching"}
          preview={!!previewGrid}
        />
      )}
    </>
  );
}
