import { useEditorFeedback } from "./flow/Feedback";
import { reviewFrame, trackingNotice } from "./analysis/outcome";
import { analysisControls } from "./analysis/engine";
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
  AnalysisStatus,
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
  Monitor,
  ChevronRight,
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
import DriveMask from "./calibration/DriveMask";
import type { DriveMaskData } from "./calibration/maskGeometry";
import { useReportRefresh } from "./calibration/useReportRefresh";
import type { OpenEditor, ReportUpdate } from "./library/openRecording";
const OverheadFinish = lazy(() => import("./calibration/OverheadFinish"));
import { useCalibration, useTrackPreview } from "./calibration/useCalibration";
import { useBackfillLimits } from "./calibration/useBackfillLimits";
import { addMark } from "./calibration/marks";
import { useFinishLine } from "./calibration/useFinishLine";
import type { BirdProjection } from "./types";
import { GridShortcut } from "./calibration/AutoTiles";

import GridInspector from "./calibration/GridInspector";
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

import { requestConflict, setupChanged, tracksChanged, tracksVersion, type EditorState } from "./library/recording";
import CalibrationPanel from "./calibration/CalibrationPanel";
const ReviewDetails = lazy(() => import("./replay/ReviewDetails"));
import { AnalysisDesk } from "./editorViews";
const confirmAction = (message: string) => window.confirm(tr(message));

export default function Workspace({
  showActivities,
  openRecording,
  initial,
  setReport,
  guide,
  drafts,
  settings,
  onLock,
  external,
  settingsOpen,
}: {
  initial: OpenEditor;
  setReport: (update: ReportUpdate) => void;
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
  const { source, sources } = initial;
  const feedback = useEditorFeedback(initial);
  const [busy, setBusy] = useState(false);
  const reports = useReportRefresh(initial, setReport);
  const { setup, result, revision, stale, refreshReport, renameResult, completeReport } = reports;
  const { job, submit, cancel, pendingReport, retryReport } = useTrackingJob(initial, setup, busy, {
    failed: feedback.fail,
    cancelled: () => feedback.notify("Canceled. Previous results were kept."),
    complete: showCompleted,
  });
  const reportIssue = pendingReport ?? stale;
  const reportStale = !!reportIssue;
  // A source handoff and a foreground save both suspend the current view.
  // Tracking still allows the finish dialog, but blocks other tools.
  const waiting = busy || external;
  const blocked = waiting || !!job;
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
  } = useRecordingPlayback(
    initial.video,
    result,
    () => initial.draft?.frame ??
      (result ? reviewFrame(result, initial.video.fps) : initial.video.source_start ?? 0),
    mode === "review",
  );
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
  const [nameTarget, setNameTarget] = useState<Car>();
  const { finishView, setFinishView, openFinish, saveOverheadFinish } =
    useFinishLine({
      calibration,
      result,
      blocked: waiting,
      job: !!job,
      task,
      switchMode,
      notify: feedback.notify,
      clearLap,
      openAnalysis,
    });
  const limits = useBackfillLimits(
    v,
    calibration,
    blocked || !!nameTarget || !!limitsView || !!finishView || reportStale,
  );
  const controls = analysisControls(settings, limits);
  const trackBird = useTrackPreview(source, reports, mapping && calibrated && !updated && !busy && limits === "ready");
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
    controls,
    blocked,
    drawing: !!boxTool,
    seek,
    feedback,
  });
  function cancelDrawing() {
    cancelBox();
    feedback.clearError();
  }
  useEffect(() => {
    if (!boxTool) return;
    if (mode !== "select" || playing || locked || frame !== boxTool.frame) {
      cancelBox();
      return;
    }
    const cancel = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) cancelDrawing();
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
    if (external || guide.open) setPlaying(false);
  }, [external, guide.open]);
  const editorBusy = !!job || busy || selecting;
  useEffect(() => onLock(editorBusy), [editorBusy, onLock]);
  function showCompleted(res: NonNullable<EditorState["result"]>) {
    completeReport(res);
    openAnalysis("review");
    restoreCars(res);
    const { first, last } = clipRange(v, res);
    resetRange(first, last);
    clearScan();
    reviewCompleted(res);
    feedback.notify(trackingNotice(res));
  }
  // Dialogs handle failed saves locally so the driver can retry without losing edits.
  async function whileBusy(action: () => Promise<void>) {
    setBusy(true);
    try {
      await action();
    } finally {
      setBusy(false);
    }
  }
  function task(action: () => Promise<void>) {
    feedback.clear();
    setPlaying(false);
    return whileBusy(action).catch((error: Error) => {
      if (requestConflict(error) === "setup") reports.invalidateSetup();
      else feedback.fail(error.message);
    });
  }
  function switchMode(next: Exclude<Mode, "review">) {
    clearLap();
    feedback.clear();
    edit(next);
    const target = next === "select" ? scanFrame : calibrationFrame(next, cal, previewGrid?.reference);
    if (target === undefined) setPlaying(false);
    else seek(target);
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
    feedback.clear();
    if (status !== "unchanged") clearScan();
    seek(seekTo);
  }
  function drawCar(id?: number) {
    if (blocked) return;
    // The worker may finish its current scan. Ignore its answer once the
    // driver has switched to manual selection.
    cancelScan(true);
    feedback.clear();
    seek(scanFrame);
    beginBox(scanFrame, id);
    replayPane.current
      ?.querySelector(".rp-view")
      ?.scrollIntoView({ block: "nearest" });
  }
  function click([x, y]: Point) {
    if (autoScale) return;
    feedback.clear();
    if (mode === "scale" || mode === "finish") {
      const next = addMark(cal, mode, frame, [x, y]);
      if (next.value) setCal(next.value);
      else {
        seek(next.seek);
        feedback.notify(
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
    feedback.clear();
    if (frame < rangeDetails.first || frame > rangeDetails.last) {
      feedback.fail("Choose a frame within this run.");
      return;
    }
    if (frame >= end) {
      feedback.fail(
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
    if (!next.cars) return feedback.fail(next.error);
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
    feedback.clear();
    resetRange(frame, savedEnd, result.cars.length === 1);
    clearScan();
    clearCars();
    clearLap();
    edit("select");
  }
  function startJob(action: TrackingAction) {
    if (locked || !controls.ready || (action === "recover" && !controls.canRecover)) return;
    return task(() => submit(action, {
      analysis: controls.engine, learnAppearance: settings.options.learn_appearance,
      result, cars, start, end, savedEnd, correcting,
    }, confirmAction));
  }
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
    feedback.notify(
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
      feedback.notify(finish.length ? "Finish line saved." : "Finish line cleared.");
    });
  const inspect = (candidate: Cal) =>
    task(async () => setInspection(await inspectGrid(source, candidate)));
  const applyTiles = (candidate: Cal) =>
    whileBusy(async () => {
      setPlaying(false);
      await applyCalibration(candidate);
      setTiles(true);
    });
  const currentStep = mode === "finish" ? "scale" : mode;
  const steps = [
    ["scale", "Track", calibrated || saved.finish.length === 2],
    ["select", "Cars", !!result],
    ["review", "Analysis report", false],
  ] as const;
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
  const saveLimits = (mask: DriveMaskData | null) =>
    whileBusy(async () => {
      const { refreshed } = await calibration.saveLimits(mask);
      clearScan();
      if (result && !refreshed) return;
      feedback.notify(
        mask
          ? "Track limits saved. Start tracking to use them."
          : "Track limits cleared.",
      );
    });
  const openLimits = () =>
    task(async () => {
      setLimitsView(await source.projection(setup, "/limits?detect=true"));
    });
  const sessionData = useMemo(() => {
    if (editing || reportStale) return null;
    return recordingSession(
      { ...v, calibration: calibrated ? saved : null },
      result,
      result?.[tracksVersion],
      { sessionId: source.sessionId, runId: source.runId, linkId: source.id },
    );
  }, [editing, reportStale, v, result, calibrated, saved, source]);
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
      feedback.notify(mappingNotice(value));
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
  }, [result]);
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
  const gridEdits = trackGuided ? showGrid && verified : autoScale && trackGrid.edits;
  const overhead = calibrated && !searching ? trackBird : undefined;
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
      onSave={(points) => whileBusy(() => saveOverheadFinish(points))}
    />
  );
  if (sessionData) {
    return (
      <Suspense fallback={<p>Opening report…</p>}>
        {feedback.reportBanner}
        <AnalysisDesk
          // Keep the current player and selection mounted when an edit is cancelled.
          key={revision}
          blocked={locked || !!finishView}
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
      gridPreview={
        !locked && !playing && gridEdits && gridEdits.data.reference === frame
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
        rate,
        setRate,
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
          controls={controls}
          fps={v.fps}
          car={focus}
          result={result}
          onCar={focusCar}
          rename={openName}
          records={records}
          recover={() => startJob("recover")}
          retry={() => startJob("retry")}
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
            feedback.clearError();
            if (correcting && cars.some((car) => car.reportId === id)) resetRange(start, end);
            removeCar(id);
          }}
          range={
            <RangePresets
              range={analysisRange}
              fps={v.fps}
              setNotice={feedback.notify}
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
          {trackBird ? (
            <TrackFromAbove
              view={trackBird}
              waiting=""
              note="Lap times appear when tracking finishes"
            />
          ) : (
            player
          )}
          <FinishWhileTracking
            hasLine={saved.finish.length === 2}
            canPlace={calibrated && !updated && !waiting}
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
          {steps.map(([key, title, complete], i) => {
            const current = key === currentStep;
            const done = !current && complete;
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
            report={result}
            fps={v.fps}
            source={source}
            task={task}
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
            detector: !!settings.info?.rf_detr,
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
      {feedback.banner}
      {!locked && !controls.ready && (mode === "select" || mode === "review") && (
        <AnalysisStatus limits={limits} adjust={adjustGrid} />
      )}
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
          canAdd={!waiting && scanFrame < end}
          canTrack={controls.ready && !locked}
          cancel={cancelDrawing}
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
