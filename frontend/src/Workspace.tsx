import { useExclusive } from "./useExclusive";
import { useEditorFeedback } from "./flow/Feedback";
import { reviewFrame, trackingNotice } from "./analysis/outcome";
import { analysisControls } from "./analysis/engine";
import { useRecordingPlayback } from "./replay/useRecordingPlayback";
import TechnicalFooter from "./flow/TechnicalFooter";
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
  BirdProjection,
  GridInspection,
  Cal,
  Car,
  Job,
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

import { requestConflict, setupChanged, tracksChanged, tracksVersion } from "./library/recording";
import CalibrationPanel from "./calibration/CalibrationPanel";
const ReviewDetails = lazy(() => import("./replay/ReviewDetails"));
import { AnalysisDesk } from "./editorViews";
const confirmAction = (message: string) => window.confirm(tr(message));

type EditorDialog =
  | { kind: "name"; car: Car }
  | { kind: "inspect"; data: GridInspection }
  | { kind: "finish" | "limits"; view: BirdProjection };

export default function Workspace({
  leave,
  initial,
  setReport,
  guide,
  settings,
  onLock,
  external,
  settingsOpen,
}: {
  initial: OpenEditor;
  setReport: (update: ReportUpdate) => void;
  leave: (draft: Draft | undefined, nextId?: string) => void;
  guide: ReturnType<typeof useGuide>;
  settings: StudioSettings;
  onLock: (busy: boolean) => void;
  external: boolean;
  settingsOpen: boolean;
}) {
  const prefs = usePreferences();
  const autoMap = useRef<"initial" | "rescan" | null>("initial");
  const { source, sources } = initial;
  const feedback = useEditorFeedback(initial);
  const { busy, pending, exclusive } = useExclusive();
  const reports = useReportRefresh(initial, setReport);
  const { setup, result, revision, stale, refreshReport, renameResult, invalidate } = reports;
  const { job, submit, cancel } = useTrackingJob(initial, setup, busy, {
    failed: feedback.fail,
    cancelled: () => feedback.notify("Canceled. Previous results were kept."),
    complete: showCompleted,
    conflict: invalidate,
  });
  const receipt = typeof stale === "object" ? stale : null;
  const reportIssue = typeof stale === "string" ? stale : receipt && "failed";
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
  const playback = useRecordingPlayback(
    initial.video,
    result,
    () => initial.draft?.frame ??
      (result ? reviewFrame(result, initial.video.fps) : initial.video.source_start ?? 0),
    mode === "review",
  );
  const { frame, playing, setPlaying, seek, focus, focusCar, clearLap } = playback;
  const {
    cars, active, boxTool, redraw, beginBox, cancelBox, removeCar, renameSelected,
    syncSavedName, restoreCars, clearCars, focusSelection, acceptSelection,
  } = useCarSelection(initial);
  const range = useAnalysisRange(initial, frame, cars);
  const { start, end, correcting, savedEnd, scanFrame, awayFromStart, resetRange } = range;
  const mapping = editing && mode === "scale" && !job && !external && !reportStale;
  const calibration = useCalibration(initial, reports, start, mode, mapping);
  const {
    video: v,
    saved,
    cal,
    tiles,
    setTiles,
    trackGrid,
    autoScale,
    previewGrid,
    calibrated,
    canUseMap,
    hasLine,
    updated,
    adjusting,
    setAdjusting,
    storeCalibration,
    mappingNotice,
  } = calibration;
  // Only navigation needs a restorable snapshot. A failed switch keeps this editor mounted.
  function leaveEditor(nextId?: string) {
    const draft = captureDraft(v, result, setup, {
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
    leave(draft, nextId);
  }
  const showActivities = () => leaveEditor();
  const [dialog, setDialog] = useState<EditorDialog>();
  const closeDialog = () => setDialog(undefined);
  const finishView = dialog?.kind === "finish" ? dialog.view : undefined;

  function openFinish() {
    if (waiting) return;
    if (!canUseMap) {
      switchMode("finish");
      if (calibrated) feedback.notify("Save or reset the current draft before using the overhead view.");
      return;
    }
    void task(async () => {
      try {
        const view = result?.bird ?? await source.projection(setup, "/overhead");
        setDialog({ kind: "finish", view });
      } catch (error) {
        if (requestConflict(error) === "setup") throw error;
        switchMode("finish");
        feedback.notify("Overhead view unavailable. Mark the line on the camera image.");
      }
    });
  }

  async function saveOverheadFinish(points: Point[]) {
    if (!finishView) return;
    const { refreshed } = await calibration.saveFinish(finishView, points);
    clearLap();
    if (result && !job) openAnalysis();
    if (result && !refreshed) return;
    if (!points.length) return feedback.notify("Finish line cleared.");
    feedback.notify(result ? "Finish line saved. Lap times updated for all cars." : "Finish line saved.");
  }

  const limits = useBackfillLimits(
    calibration,
    blocked || !!dialog || reportStale,
  );
  const controls = analysisControls(settings, limits);
  const trackBird = useTrackPreview(source, reports, mapping && canUseMap && !busy && limits === "ready");
  const detection = useCarDetection({
    source,
    setup,
    invalidateSetup: () => invalidate("setup"),
    frame,
    range,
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
  const { picker, locked, cancelScan, clearScan } = detection;
  const { finding, pending: selecting } = picker;
  function cancelDrawing() {
    cancelBox();
    feedback.clearError();
  }
  useEffect(() => {
    if (boxTool && (mode !== "select" || playing || locked || frame !== boxTool.frame))
      cancelBox();
  }, [boxTool, mode, frame, playing, locked]);
  function openName() {
    setPlaying(false);
    if (focus) setDialog({ kind: "name", car: focus });
  }
  async function saveName(name: string) {
    if (dialog?.kind !== "name") return;
    const { car: nameTarget } = dialog;
    await renameResult(nameTarget.id, name);
    syncSavedName(nameTarget.id, nameTarget.name, name);
  }
  useEffect(() => {
    if (external || guide.open) setPlaying(false);
  }, [external, guide.open]);
  const editorBusy = !!job || busy || selecting;
  useEffect(() => onLock(editorBusy), [editorBusy, onLock]);
  async function showCompleted(receipt: Job, signal?: AbortSignal) {
    const res = await refreshReport(setup, signal, receipt);
    if (!res) return;
    openAnalysis("review");
    restoreCars(res);
    const { first, last } = clipRange(v, res);
    resetRange(first, last);
    clearScan();
    playback.reviewCompleted(res);
    feedback.notify(trackingNotice(res));
  }
  // A skipped write must never be mistaken for a successful dialog save.
  async function saveDialog(action: () => Promise<void>) {
    if (pending.current) throw new Error("Another operation is in progress. Try again.");
    await exclusive(action);
  }
  function task(action: () => Promise<unknown>) {
    feedback.clear();
    setPlaying(false);
    return exclusive(action).catch((error: Error) => {
      if (requestConflict(error) === "setup") invalidate("setup");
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
    const status = range.changeRange(first, last, () => confirmAction(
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
      if (next.value) calibration.setCal(next.value);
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
    const match = picker.available.find((candidate) => candidate && contains(candidate));
    if (match) return pickSuggestion(match);
    place(x, y);
  }
  function pickSuggestion(suggestion: Suggestion) {
    void detection.checkSuggestion(suggestion, () => place(suggestion.x, suggestion.y, suggestion.bbox, true));
  }
  function place(x: number, y: number, box?: Car["bbox"], detected = false) {
    if (mode !== "select" || locked || playing) return;
    feedback.clear();
    if (frame < range.details.first || frame > range.details.last) {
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
    if (!sameFrame) detection.retainScanAt(frame);
    range.setSelectionStart(frame);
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
  const save = () =>
    task(async () => {
      if (!calibration.lineOnly) return applyCalibration(cal);
      const { data: { finish } } = await calibration.saveTiming();
      leaveCalibration();
      feedback.notify(finish.length ? "Finish line saved." : "Finish line cleared.");
    });
  const inspect = (candidate: Cal) =>
    task(async () => setDialog({ kind: "inspect", data: await inspectGrid(source, candidate) }));
  const applyTiles = (candidate: Cal) =>
    saveDialog(async () => {
      setPlaying(false);
      await applyCalibration(candidate);
      setTiles(true);
    });
  const currentStep = mode === "finish" ? "scale" : mode;
  const steps = [
    ["scale", "Track", calibrated || hasLine],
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
  const saveLimits = (mask: DriveMaskData | null) =>
    saveDialog(async () => {
      const { refreshed } = await calibration.saveLimits(mask);
      if (result && !refreshed) return;
      feedback.notify(
        mask
          ? "Track limits saved. Start tracking to use them."
          : "Track limits cleared.",
      );
    });
  const openLimits = () =>
    task(async () => {
      setDialog({ kind: "limits", view: await source.projection(setup, "/limits?detect=true") });
    });
  const sessionData = useMemo(() => {
    if (editing || reportStale) return null;
    return recordingSession(
      v,
      result,
      result?.[tracksVersion],
      { sessionId: source.sessionId, runId: source.runId, linkId: source.id },
    );
  }, [editing, reportStale, v, result, source]);
  // Map the track as soon as the floor tiles are found, so the driver sees it happen.
  const proposal =
    trackGrid.state.kind === "ready" ? trackGrid.edits?.cal : undefined;
  useEffect(() => {
    if (!mapping || busy || dialog || !proposal || proposal.finish.length === 1 || !autoMap.current) return;
    if (calibrated && autoMap.current === "initial") return;
    autoMap.current = null;
    void task(async () => {
      const { data: value } = await storeCalibration(proposal);
      setTiles(true);
      trackGrid.manual();
      seek(value.reference ?? 0);
      feedback.notify(mappingNotice(value));
    });
  }, [proposal, mapping, busy, dialog]);
  function scanAgain() {
    setShowGrid(true);
    autoMap.current = "rescan";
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
    finish: hasLine ? "Set. Lap times use it" : "Not set yet",
    limits: saved.drive_mask?.outer.length
      ? "On. Anything off the track is ignored"
      : "Ignore anything off the track",
    lens: v.lens ? "Correction is on" : "Straighten curved edges",
    onGrid: adjustGrid,
    onFinish: canUseMap ? openFinish : () => switchMode("finish"),
    onLimits: canUseMap ? openLimits : undefined,
    onLens: adjustGrid,
  };
  const searching = trackGrid.state.kind === "searching";
  const trackGuided =
    !job &&
    mode === "scale" &&
    !adjusting &&
    (calibrated || autoScale);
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
  if ((reportStale || reportDialog) && !job && !dialog) {
    const messages = {
      setup: setupChanged,
      changed: tracksChanged,
      failed: receipt
        ? "Tracking finished. The report could not be opened."
        : "Changes saved. The report could not be refreshed.",
    };
    return (
      <>
        {reportIssue && (
          <section className="banner warn report-refresh" role="alert">
            <span>{messages[reportIssue]}</span>
            {reportIssue === "failed" && (
              <button
                type="button"
                className="cta"
                disabled={locked}
                onClick={() => task(receipt ? () => showCompleted(receipt) : refreshReport)}
              >
                Refresh report
              </button>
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
      hasLine={hasLine}
      onClose={closeDialog}
      onCamera={() => {
        closeDialog();
        switchMode("finish");
      }}
      onSave={(points) => saveDialog(() => saveOverheadFinish(points))}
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
          choose={leaveEditor}
          exit={leaveReport}
        />
        <Suspense fallback={null}>{finishDialog}</Suspense>
      </Suspense>
    );
  }
  const analysisRange = { start, end, details: range.details, change: changeRange };
  const needsMap = mode === "review" && !result?.bird;
  const player = (
    <RacePlayer
      gridPreview={
        !locked && !playing && gridEdits && gridEdits.data.reference === frame
          ? gridEdits
          : undefined
      }
      finding={finding}
      suggestions={picker.available}
      range={mode === "select" ? analysisRange : undefined}
      playback={playback}
      {...{
        mode,
        result,
        cars,
        cal,
        click,
        active,
      }}
      cancelDrawing={boxTool ? cancelDrawing : undefined}
      onBox={(box) => place(box[0] + box[2] / 2, box[1] + box[3] / 2, box)}
      disabled={locked || autoScale || trackGuided}
      video={v}
    />
  );
  const reviewing = mode === "review" && !!focus && !!result;
  const records = reviewing && (
    <CarRecords video={v} result={result} playback={playback} onFinish={locked ? undefined : openFinish} />
  );
  function renderPanel() {
    if (reviewing)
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
          cars={cars}
          picker={picker}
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
          range={analysisRange}
          setNotice={feedback.notify}
          restore={result ? () => {
            resetRange(result.start_frame, savedEnd);
            clearScan();
            restoreCars(result);
            seek(result.start_frame);
          } : undefined}
          mapTrack={calibrated ? undefined : () => switchMode("scale")}
        />
      );
    return (
      <CalibrationPanel
        pause={() => setPlaying(false)}
        {...{
          mode,
          frame,
          calibration,
          fit,
          fitMode,
          locked,
          switchMode,
          seek,
          inspect,
          applyTiles,
          openFinish,
          task,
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
            hasLine={hasLine}
            canPlace={canUseMap && !waiting}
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
        {dialog?.kind === "name" && (
          <CarNameDialog
            car={dialog.car}
            save={saveName}
            close={closeDialog}
          />
        )}
        {finishDialog}
        {dialog?.kind === "limits" && (
          <DriveMask
            view={dialog.view}
            value={saved.drive_mask}
            onClose={closeDialog}
            onSave={saveLimits}
          />
        )}
        {dialog?.kind === "inspect" && (
          <GridInspector
            editor={source}
            video={v}
            data={dialog.data}
            correction={
              cal.finish.length !== 1 && !(mode === "review" && updated)
                ? { cal: mode === "review" ? saved : cal, apply: applyTiles }
                : undefined
            }
            onClose={closeDialog}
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
            ranged: range.details.kind !== "whole",
            clipped: range.details.clipped,
            calibrated,
            changed: updated,
            longVideo: range.details.firstEnd !== undefined,
            trackGuided,
            returnToReport: returnTo === "review",
            grid: trackGrid.state.kind,
            corners: cal.points.length,
            finishPoints: cal.finish.length,
            lineSaved: hasLine,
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
          cancel={waiting ? undefined : () => task(cancel)}
        />
      )}
      {needsMap && !calibrated && !result?.bird_error && !job && (
        <GridShortcut
          search={trackGrid}
          open={openGridSetup}
          disabled={locked}
          count={cal.points.length}
        />
      )}
      {needsMap && (calibrated || result?.bird_error) && (
        <div className={"banner" + (result?.bird_error ? " warn" : "")} role="status">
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
          {...{ finding, awayFromStart, start, end }}
          resume={range.resume}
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
      {!job && reviewing && (
        <>
          {result.calibration && records}
          <Suspense fallback={<p>Loading session…</p>}>
            <ReviewDetails
              fps={v.fps}
              onCalibrate={() => switchMode("scale")}
              {...{ result, focus, playback, locked, openFinish, showFrame }}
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
          searching={searching}
          preview={!!previewGrid}
        />
      )}
    </>
  );
}
