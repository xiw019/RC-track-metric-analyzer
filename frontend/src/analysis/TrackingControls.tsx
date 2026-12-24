import { MousePointerSquareDashed, Play, X } from "lucide-react";
import { FlowHead } from "../flow/Flow";
import type { LimitsStatus } from "./engine";
import type { Car } from "../types";
import type { TrackingProgressJob } from "./trackingJob";
import {
  followLabel,
  maxCars,
  selectionHint,
  type SelectionState,
} from "./selection";

export function AnalysisStatus({ limits, adjust }: { limits: LimitsStatus; adjust: () => void }) {
  if (limits === "draft")
    return (
      <div className="banner" role="status">
        <span>Save or reset your calibration to continue.</span>
        <button type="button" onClick={adjust}>Adjust the grid</button>
      </div>
    );
  return (
    <div className="banner" role="status">
      {limits === "checking"
        ? "Checking track limits. You can still select cars manually."
        : "Checking this computer…"}
    </div>
  );
}

type SelectionProps = SelectionState & {
  start: number;
  end: number;
  resume: boolean;
  canAdd: boolean;
  canTrack: boolean;
  cancel: () => void;
  add: () => void;
  track: () => void;
};

export function SelectionActions(props: SelectionProps) {
  const { count, drawing, start, end, resume, canAdd, canTrack } = props;
  return (
    <FlowHead
      title="Which cars do you want to follow?"
      sub={<span role="status">{selectionHint(props)}</span>}
    >
      <div className="cp-actions">
        {drawing ? (
          <button type="button" className="text-btn" onClick={props.cancel}>
            <X size={16} /> Cancel
          </button>
        ) : (
          <button
            type="button"
            className="text-btn"
            disabled={!canAdd || count >= maxCars}
            onClick={props.add}
          >
            <MousePointerSquareDashed size={16} /> Add manually
          </button>
        )}
        <button
          className="cta"
          disabled={!count || start >= end || !canTrack || drawing}
          title={`F${start} to F${end}`}
          onClick={props.track}
        >
          <Play fill="currentColor" size={15} />
          {followLabel(count, start, resume)}
        </button>
      </div>
    </FlowHead>
  );
}

function listNames(cars: { name: string }[]) {
  const names = cars.map((c) => c.name);
  return names.length <= 1
    ? (names[0] ?? "your cars")
    : names.slice(0, -1).join(", ") + " and " + names.at(-1);
}

export function TrackingProgress({
  job,
  cars,
  technical,
  cancel,
}: {
  job: TrackingProgressJob;
  cars: Pick<Car, "name">[];
  technical: boolean;
  cancel?: () => void;
}) {
  const percent = Math.round(job.progress * 100);
  const detail = technical && job.message ? " " + job.message : "";
  const notice = job.reconnecting ? "Reconnecting to tracking…"
    : job.cancelUnconfirmed ? "Cancellation not confirmed. Try again." : null;
  return (
    <FlowHead
      title={"Following " + listNames(cars)}
      sub={
        notice ? <span role="status">{notice}</span> :
          percent + "% done. Run analysis opens here when it finishes." + detail
      }
    >
      <button type="button" className="text-btn" disabled={!cancel} onClick={cancel}>
        Cancel
      </button>
      <div
        className="flow-progress"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
      >
        <i style={{ width: job.progress * 100 + "%" }} />
      </div>
    </FlowHead>
  );
}
