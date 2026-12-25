import type { ReactNode } from "react";
import { ChevronRight, RotateCcw, Map as TrackMap } from "lucide-react";
import type { BirdProjection, Cal } from "../types";
import { TrackFromAbove } from "../flow/Flow";
import { FloorGrid } from "./VerifiedGrid";
import { LimitsOutline } from "./DriveMask";
import CalibrationStatus from "./CalibrationStatus";
import type { GridEdits } from "./useGridEdits";
import type { useCalibration } from "./useCalibration";

type Props = {
  children: ReactNode;
  calibration: ReturnType<typeof useCalibration>;
  overhead: BirdProjection | null | undefined;
  verified?: GridEdits;
  frame: number;
  locked: boolean;
  showGrid: boolean;
  setShowGrid: (show: boolean) => void;
  seek: (frame: number) => void;
  scanAgain: () => void;
  adjustGrid: () => void;
  saveGrid: (cal: Cal) => void;
  returnToReport: boolean;
  /** The results predate the track limits. */
  outdated: boolean;
  proceed: () => void;
};

export default function GuidedGrid({
  children,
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
  saveGrid,
  returnToReport,
  outdated,
  proceed,
}: Props) {
  const { saved, calibrated, trackGrid } = calibration;
  const mapFailed = overhead === null;
  const searching = trackGrid.state.kind === "searching";
  const scanFailed =
    trackGrid.state.kind === "manual" && !!trackGrid.state.message;
  const busy = locked || !!verified?.pending;
  const blocked = busy || !!verified?.changed;
  function actionLabel() {
    if (verified?.pending) return "Checking grid…";
    if (verified?.changed) return "Save grid";
    if (outdated) return "Track again";
    return returnToReport
      ? "Looks right, back to Run analysis"
      : "Looks right, choose cars";
  }
  return (
    <>
      <CalibrationStatus
        searching={searching}
        calibrated={calibrated}
        ready={!!overhead}
        failed={!searching && (scanFailed || mapFailed)}
        count={saved.tile_points?.length}
        limited={!!saved.drive_mask?.outer.length}
      />
      <div className="desk track-desk" data-scanning={searching}>
        {children}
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
            disabled={busy}
            onClick={verified.undo}
          >
            Undo
          </button>
        )}
        <button
          type="button"
          className="text-btn"
          disabled={blocked || searching}
          onClick={scanAgain}
        >
          <RotateCcw size={15} /> Scan again
        </button>
        <button
          type="button"
          className="text-btn"
          disabled={blocked}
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
          disabled={!calibrated || busy || searching}
          onClick={() =>
            verified?.changed ? saveGrid(verified.cal) : proceed()
          }
        >
          {actionLabel()} <ChevronRight size={16} />
        </button>
      </div>
    </>
  );
}
