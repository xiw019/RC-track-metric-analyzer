import { ArrowRight, ChevronLeft, ChevronRight, Focus, Pencil, RotateCcw, ScanSearch } from "lucide-react";
import type { Result, ResultCar } from "../types";
import type { AnalysisControls } from "./engine";
import { carColor } from "../replay/paths";
import { frameNavigation, summarizeFrames } from "../replay/frameData";

type Position = {
  result: Result;
  frame: number;
  fps: number;
  savedEnd: number;
  seek: (frame: number) => void;
  locked: boolean;
};

type Props = Position & {
  controls: AnalysisControls;
  rename: (car: ResultCar) => void;
  retry: () => void;
  reselect: () => void;
  recover: () => void;
};

function SavedCar({
  car, result, frame, fps, savedEnd, seek, locked, rename,
}: Position & { car: ResultCar; rename: () => void }) {
  const first = result.start_frame;
  const summary = summarizeFrames(car.samples, first, savedEnd);
  const firstLongGap = summary.gaps.find((gap) => gap.to - gap.from + 1 >= fps / 2);
  const { inside, previousFrame, after, target } = frameNavigation(summary, frame, firstLongGap);
  const previousLabel = inside ? "Last frame before gap" : "Previous gap";
  const lastGood = target && target.from > first ? target.from - 1 : undefined;
  const viewGap = lastGood == null || frame === lastGood;
  return (
    <div className="repair">
      <div className="line">
        <strong translate="no" style={{ color: carColor(car.id) }}>{car.name}</strong>
        <button
          type="button"
          className="icon-btn"
          title="Rename car"
          aria-label={"Rename " + car.name}
          disabled={locked}
          onClick={rename}
        >
          <Pencil size={15} />
        </button>
      </div>
      <div className="line gap-info">
        <span>{summary.missing} missed</span>
        <div>
          <button
            type="button"
            title={previousLabel}
            aria-label={previousLabel}
            disabled={previousFrame == null || previousFrame < first}
            onClick={() => previousFrame != null && seek(previousFrame)}
          >
            <ChevronLeft size={15} />
          </button>
          <button
            type="button"
            title="Next gap"
            aria-label="Next gap"
            disabled={!after}
            onClick={() => after && seek(after.from)}
          >
            <ChevronRight size={15} />
          </button>
        </div>
      </div>
      {target && (
        <div className="line">
          <span>
            Gap at F{target.from}
            {target.to > target.from ? "–" + target.to : ""}
          </span>
          <button
            type="button"
            className="gap-jump"
            disabled={viewGap && frame === target.from}
            onClick={() => seek(viewGap ? target.from : lastGood)}
          >
            {viewGap ? "View gap" : "Before gap"}
            <ArrowRight size={13} />
          </button>
        </div>
      )}
    </div>
  );
}

// Corrections start from the saved tracks, so they belong beside car selection.
export default function TrackingRepair({
  controls, rename, retry, reselect, recover, ...position
}: Props) {
  const { result, frame, savedEnd, locked } = position;
  const canReselect = frame >= result.start_frame && frame < savedEnd;
  const missing = result.cars.some((car) => car.samples.some((sample) => !sample.observed));
  function recoveryTitle() {
    if (!controls.ready) return undefined;
    if (!controls.canRecover) return "Check the recovery options under Track";
    return missing ? "Review missing frames using the recovery options under Track" : "No gaps to scan";
  }
  return (
    <section className="cp-saved" aria-label="Saved tracking">
      <h3>Saved tracking</h3>
      {result.cars.map((car) => (
        <SavedCar key={car.id} {...position} car={car} rename={() => rename(car)} />
      ))}
      <div className="repair">
        <div className="actions">
          <button
            type="button"
            disabled={locked || !controls.ready}
            onClick={retry}
            title={`Track all cars again from F${result.start_frame} using the original boxes`}
          >
            <RotateCcw size={14} />
            Track again
          </button>
          <button
            type="button"
            disabled={locked || !canReselect}
            onClick={reselect}
            title={canReselect ? "Pause and reselect the car on this frame" : "Choose a frame before the last one"}
          >
            <Focus size={14} />
            Reselect car
          </button>
          <button
            type="button"
            disabled={!controls.canRecover || locked || !missing}
            title={recoveryTitle()}
            onClick={recover}
          >
            <ScanSearch size={15} />
            {result.recovery ? "Rescan gaps" : "Scan gaps"}
          </button>
        </div>
      </div>
    </section>
  );
}
