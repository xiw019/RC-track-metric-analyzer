import { useReplayDisplay } from "./ReplayDisplay";
import { displaySpeed } from "./speedColors";
import { useMemo, useState, type ReactNode } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Flag,
  Focus,
  Gauge,
  Pencil,
  RotateCcw,
  Route,
  ScanSearch,
  TableProperties,
  Timer,
} from "lucide-react";
import type { Result, ResultCar } from "../types";
import { appearanceSummary, type AnalysisControls } from "../analysis/engine";
import { carColor, sampleAtFrame } from "./paths";
import { nearbyFrames, summarizeFrames } from "./frameData";
import { trackingStatus } from "./tracking";
import GMeter from "./GMeter";

interface Props {
  result: Result;
  car: ResultCar;
  frame: number;
  fps: number;
  savedEnd: number;
  seek: (frame: number) => void;
  onCar: (n: number) => void;
  rename: () => void;
  controls: AnalysisControls;
  locked: boolean;
  records: ReactNode;
  recover: () => void;
  retry: () => void;
  reselect: () => void;
}
const number = (n?: number | null, digits = 1) =>
  n == null ? "—" : n.toFixed(digits);
function readout(
  label: string,
  icon: typeof Timer,
  value: string,
  unit: string,
) {
  const Icon = icon;
  return (
    <div>
      <span>
        <Icon size={14} />
        {label}
      </span>
      <strong>{value}</strong>
      {unit && (
        <>
          {" "}
          <small>{unit}</small>
        </>
      )}
    </div>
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
  const { gaps, missing, omitted, candidates, matches } = useMemo(
    () => summarizeFrames(samples, first, savedEnd),
    [samples, first, savedEnd],
  );
  const s = sampleAtFrame(samples, frame);
  const measured = s?.observed ? s : undefined;
  const status = frame < first || frame > savedEnd ? "Out of range" : trackingStatus(s);
  const emptyScan = omitted ? "No recorded gaps to scan" : "No gaps to scan";
  function recoveryTitle() {
    if (!controls.ready) return undefined;
    if (!controls.canRecover) return "Check the recovery options under Track";
    return missing ? "Review missing frames using the recovery options under Track" : emptyScan;
  }
  const nextMatch = matches.find(n => n > frame) ?? matches[0];
  const { unit } = useReplayDisplay();
  const speed = displaySpeed(measured?.speed ?? null, unit);
  const peak = displaySpeed(stats.top_speed, unit);
  const max = peak ? Math.ceil(peak / 5) * 5 : 0;
  const fraction = max && speed != null ? Math.min(speed / max, 1) : 0;

  const gapIndex = gaps.findIndex((g) => g.to >= frame);
  const gap = gaps[gapIndex];
  const inside = gap && gap.from <= frame;
  const before = gapIndex < 0 ? gaps.at(-1) : gaps[gapIndex - 1];
  const after = inside ? gaps[gapIndex + 1] : gap;
  const previousFrame = inside ? gap.from - 1 : before?.from;
  const firstLongGap = gaps.find((g) => g.to - g.from + 1 >= fps / 2);
  const showRepair = details || !!firstLongGap || stats.observed_fraction < 0.8;
  const target =
    inside || gap?.from === frame + 1 ? gap : (firstLongGap ?? gaps[0]);
  const appearance = appearanceSummary(result.association);
  const lastGood = target && target.from > first ? target.from - 1 : undefined;
  const viewGap = lastGood == null || frame === lastGood;
  const coverage = number(stats.observed_fraction * 100);
  const xy = (title: string, x?: number, y?: number, digits = 1) => (
    <div className="coords">
      <span>{title}</span>
      <b>
        <i>X</i>
        {number(x, digits)}
      </b>
      <b>
        <i>Y</i>
        {number(y, digits)}
      </b>
    </div>
  );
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
          <div className="car-choose">
            <i style={{ background: carColor(car.id) }} />
            <select
              aria-label="Select car for telemetry"
              title={car.name}
              value={car.id}
              onChange={(e) => onCar(+e.target.value)}
            >
              {result.cars.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
            <ChevronDown size={14} />
          </div>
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
      {details ? (
        <div className="frame-details">
          <div className="line">
            <label>
              Frame <b>F{frame}</b>
            </label>
            <small>{number(frame / fps, 3)} s</small>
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
                  {row?.recovery ? number(row.recovery.score * 100) + "%" : "—"}
                </span>
                <span>{number(displaySpeed(row?.observed ? row.speed : null, unit))}</span>
              </button>
            ))}
          </div>
        </div>
      ) : !result.calibration ? (
        <>
          <div className="line">
            <span className={"observed" + (!s?.observed ? " pending" : "")}>
              <i />
              {status}
            </span>
            <small>F{frame}</small>
          </div>
          {records}
        </>
      ) : (
        <>
          <div className="readout">
            <div className="line">
              <span>Current speed</span>
              <span className={"observed" + (!s?.observed ? " pending" : "")}>
                <i />
                {status}
              </span>
            </div>
            <div className="speed">
              <strong>{number(speed)}</strong>
              <em>{unit}</em>
              <span
                className="tangent"
                data-phase={measured?.phase}
                title="Tangential acceleration estimated from consecutive track positions"
              >
                {measured?.phase === "accel"
                  ? "Accelerating"
                  : measured?.phase === "decel"
                    ? "Slowing"
                    : measured?.phase === "steady"
                      ? "Steady"
                      : "No trend"}
                <b>
                  {measured?.accel != null && measured.accel > 0 ? "+" : ""}
                  {number(measured?.accel)} m/s²
                </b>
              </span>
            </div>
            <div aria-hidden="true" className="tach">
              {Array.from({ length: 44 }, (_, i) => (
                <i
                  key={i}
                  className={i < Math.round(44 * fraction) ? "lit" : ""}
                />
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
          <div className="metrics">
            {readout("Avg. speed", Timer, number(displaySpeed(stats.average_speed, unit)), unit)}
            {readout("Top speed", Gauge, number(peak), unit)}
            {readout(
              "Distance",
              Route,
              number(stats.measured_distance, 2),
              "m",
            )}
            {readout("Full laps", Flag, String(car.laps.length), "")}
          </div>
        </>
      )}
      <div className="quality">
        <div className="line">
          <b>Tracking coverage</b>
          <strong>{coverage}%</strong>
        </div>
        <div className="coverage">
          <div style={{ width: coverage + "%" }} />
        </div>
        <div className="line gap-info">
          <span>
            {missing} missed · {candidates}{" "}
            {candidates === 1 ? "candidate" : "candidates"}
          </span>
          <div>
            <button
              title={inside ? "Last frame before gap" : "Previous gap"}
              aria-label={inside ? "Last frame before gap" : "Previous gap"}
              disabled={
                previousFrame == null || previousFrame < result.start_frame
              }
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
          {details ? (
            <>
              <ArrowLeft size={15} />
              Overview
            </>
          ) : (
            <>
              <TableProperties size={15} />
              Frame data
            </>
          )}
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
