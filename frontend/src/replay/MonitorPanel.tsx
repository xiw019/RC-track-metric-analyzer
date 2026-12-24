import { useReplayDisplay } from "./ReplayDisplay";
import { displaySpeed, trends } from "./speedColors";
import { useMemo, useState, type ReactNode } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Focus,
  Pencil,
  RotateCcw,
  ScanSearch,
  TableProperties,
} from "lucide-react";
import type { Result, ResultCar } from "../types";
import { appearanceSummary, type AnalysisControls } from "../analysis/engine";
import { reading, TelemetryCar, TelemetryMetrics, TrackingCoverage } from "./Telemetry";
import { sampleAtFrame } from "./paths";
import { frameNavigation, nearbyFrames, summarizeFrames } from "./frameData";
import { trackingStatus } from "./tracking";
import GMeter from "./GMeter";

interface TelemetryProps {
  result: Result;
  car: ResultCar;
  frame: number;
  fps: number;
  savedEnd: number;
  seek: (frame: number) => void;
  records: ReactNode;
}

interface Props extends TelemetryProps {
  onCar: (n: number) => void;
  rename: () => void;
  controls: AnalysisControls;
  locked: boolean;
  recover: () => void;
  retry: () => void;
  reselect: () => void;
}

const xy = (title: string, x?: number, y?: number, digits = 1) => (
  <div className="coords">
    <span>{title}</span>
    <b>
      <i>X</i>
      {reading(x, digits)}
    </b>
    <b>
      <i>Y</i>
      {reading(y, digits)}
    </b>
  </div>
);

function TelemetryBody({
  car, result, frame, savedEnd, fps, seek, records, details,
}: TelemetryProps & { details: boolean }) {
  const { unit } = useReplayDisplay();
  const { samples, stats } = car;
  const first = result.start_frame;
  const s = sampleAtFrame(samples, frame);
  const measured = s?.observed ? s : undefined;
  if (details) return (
    <div className="frame-details">
      <div className="line">
        <label>
          Frame <b>F{frame}</b>
        </label>
        <small>{reading(frame / fps, 3)} s</small>
      </div>
      {s?.state === "lost"
        ? xy("Center · px")
        : xy("Center · px", s?.x, s?.y)}
      {xy("Ground · m", measured?.world?.[0], measured?.world?.[1], 2)}
      {s?.recovery && (
        <div className="candidate">
          {xy(
            s.state === "rf-confirmed" ? "RF match · px" : "Candidate · px",
            s.recovery.x,
            s.recovery.y,
          )}
        </div>
      )}
      <div className="frame-table">
        <div className="tr">
          <span>Frame</span>
          <span>Status</span>
          <span title="RF-DETR detection confidence">RF score</span>
          <span>{unit}</span>
        </div>
        {nearbyFrames(samples, frame, first, savedEnd).map(({ frame: n, sample: row }) => (
          <button
            className="tr"
            aria-current={n === frame}
            key={n}
            onClick={() => seek(n)}
          >
            <span>{n}</span>
            <span>{trackingStatus(row)}</span>
            <span>
              {row?.recovery ? reading(row.recovery.score * 100) + "%" : "—"}
            </span>
            <span>{reading(displaySpeed(row?.observed ? row.speed : null, unit))}</span>
          </button>
        ))}
      </div>
    </div>
  );

  const status = frame < first || frame > savedEnd ? "Out of range" : trackingStatus(s);
  const indicator = <span className={measured ? "observed" : "observed pending"}><i />{status}</span>;
  if (!result.calibration) return (
    <>
      <div className="line">{indicator}<small>F{frame}</small></div>
      {records}
    </>
  );

  const speed = displaySpeed(measured?.speed ?? null, unit);
  const peak = displaySpeed(stats.top_speed, unit);
  const max = peak ? Math.ceil(peak / 5) * 5 : 0;
  const lit = max && speed != null ? Math.round(44 * (speed / max)) : 0;
  const trend = measured?.phase && trends[measured.phase];
  return (
    <>
      <div className="readout">
        <div className="line">
          <span>Current speed</span>
          {indicator}
        </div>
        <div className="speed">
          <strong>{reading(speed)}</strong>
          <em>{unit}</em>
          <span
            className="tangent"
            data-phase={measured?.phase}
            title="Tangential acceleration estimated from consecutive track positions"
          >
            {trend?.label ?? "No trend"}
            <b>
              {measured?.accel != null && measured.accel > 0 ? "+" : ""}
              {reading(measured?.accel)} m/s²
            </b>
          </span>
        </div>
        <div aria-hidden="true" className="tach">
          {Array.from({ length: 44 }, (_, i) => (
            <i key={i} className={i < lit ? "lit" : ""} />
          ))}
        </div>
        {max > 0 ? (
          <div className="ticks">
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <span key={v}>{+(max * v).toFixed(2)}</span>
            ))}
          </div>
        ) : (
          <p>
            {stats.top_speed == null
              ? "No speed data yet."
              : "No movement detected."}
          </p>
        )}
      </div>
      {result.bird && <GMeter samples={samples} frame={frame} fps={fps} />}
      <TelemetryMetrics car={car} />
    </>
  );
}

export default function MonitorPanel({
  result,
  car,
  frame,
  fps,
  savedEnd,
  seek,
  onCar,
  rename,
  locked,
  controls,
  records,
  recover,
  retry,
  reselect,
}: Props) {
  const [details, setDetails] = useState(false);
  const { stats, samples } = car;
  const first = result.start_frame;
  const canReselect = frame >= first && frame < savedEnd;
  const summary = useMemo(
    () => summarizeFrames(samples, first, savedEnd),
    [samples, first, savedEnd],
  );
  const { gaps, missing, omitted, candidates, matches } = summary;
  const firstLongGap = useMemo(
    () => gaps.find((g) => g.to - g.from + 1 >= fps / 2),
    [gaps, fps],
  );
  const { inside, previousFrame, after, target, nextMatch } = frameNavigation(summary, frame, firstLongGap);
  const DetailsIcon = details ? ArrowLeft : TableProperties;
  const previousLabel = inside ? "Last frame before gap" : "Previous gap";
  const emptyScan = omitted ? "No recorded gaps to scan" : "No gaps to scan";
  function recoveryTitle() {
    if (!controls.ready) return undefined;
    if (!controls.canRecover) return "Check the recovery options under Track";
    return missing ? "Review missing frames using the recovery options under Track" : emptyScan;
  }
  const showRepair = details || !!firstLongGap || stats.observed_fraction < 0.8;
  const appearance = appearanceSummary(result.association);
  const lastGood = target && target.from > first ? target.from - 1 : undefined;
  const viewGap = lastGood == null || frame === lastGood;
  return (
    <aside className="pane inspector">
      <div className="line">
        <h2>
          {details ? (
            <button
              className="text-btn"
              aria-label="Back to telemetry"
              onClick={() => setDetails(false)}
            >
              <ArrowLeft size={17} />
              Frame data
            </button>
          ) : (
            <>
              <Activity size={18} />
              Telemetry
            </>
          )}
        </h2>
        <div className="car-controls">
          <TelemetryCar cars={result.cars} car={car} onCar={onCar} />
          <button
            type="button"
            className="icon-btn"
            title="Rename car"
            aria-label="Rename car"
            onClick={rename}
            disabled={locked}
          >
            <Pencil size={15} />
          </button>
        </div>
      </div>
      <TelemetryBody {...{ car, result, frame, savedEnd, fps, seek, records, details }} />
      <div className="quality">
        <TrackingCoverage car={car} bar />
        <div className="line gap-info">
          <span>
            {missing} missed · {candidates}{" "}
            {candidates === 1 ? "candidate" : "candidates"}
          </span>
          <div>
            <button
              title={previousLabel}
              aria-label={previousLabel}
              disabled={previousFrame == null || previousFrame < first}
              onClick={() => previousFrame != null && seek(previousFrame)}
            >
              <ChevronLeft size={15} />
            </button>
            <button
              title="Next gap"
              aria-label="Next gap"
              disabled={!after}
              onClick={() => after && seek(after.from)}
            >
              <ChevronRight size={15} />
            </button>
          </div>
        </div>
        {omitted > 0 && <div className="line"><span>No data</span><span>{omitted}</span></div>}
        {appearance && (
          <div className="line">
            <span>Appearance model</span>
            <strong>{appearance}</strong>
          </div>
        )}
        {matches.length > 0 && (
          <div className="line">
            <span>
              {matches.length} ReID {matches.length === 1 ? "match" : "matches"}
            </span>
            <button
              className="gap-jump"
              aria-label="Review ReID match"
              title="Jump to the next frame where this car was identified after a gap"
              onClick={() => seek(nextMatch)}
            >
              Review F{nextMatch} <ArrowRight size={13} />
            </button>
          </div>
        )}
        {showRepair && target && (
          <div className="repair">
            <div className="line">
              <span>
                Gap at F{target.from}
                {target.to > target.from ? "–" + target.to : ""}
              </span>
              <button
                className="gap-jump"
                disabled={viewGap && frame === target.from}
                onClick={() => seek(viewGap ? target.from : lastGood)}
              >
                {viewGap ? "View gap" : "Before gap"}
                <ArrowRight size={13} />
              </button>
            </div>
            <div className="actions">
              <button
                disabled={locked || !controls.ready}
                onClick={retry}
                title={`Track all cars again from F${result.start_frame} using the original boxes`}
              >
                <RotateCcw size={14} />
                Track again
              </button>
              <button
                disabled={locked || !canReselect}
                onClick={reselect}
                title={
                  canReselect
                    ? "Pause and reselect the car on this frame"
                    : "Choose a frame before the last one"
                }
              >
                <Focus size={14} />
                Reselect car
              </button>
            </div>
          </div>
        )}
      </div>
      <div className="monitor-actions">
        <button onClick={() => setDetails(!details)}>
          <DetailsIcon size={15} />
          {details ? "Overview" : "Frame data"}
        </button>
        <button
          disabled={!controls.canRecover || locked || !missing}
          title={recoveryTitle()}
          onClick={recover}
        >
          <ScanSearch size={15} />
          {result.recovery ? "Rescan gaps" : "Scan gaps"}
        </button>
      </div>
    </aside>
  );
}
