import { useMemo, useState } from "react";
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
  Ruler,
} from "lucide-react";
import type { Result, ResultCar, Sample } from "./types";
import { carColor } from "./RacePlayer";
import GMeter from "./GMeter";

interface Props {
  result: Result;
  car: ResultCar;
  frame: number;
  fps: number;
  seek: (frame: number) => void;
  onCar: (n: number) => void;
  rename: () => void;
  rf: boolean;
  locked: boolean;
  calibrate: () => void;
  recover: () => void;
  retry: () => void;
  reselect: () => void;
  canReselect: boolean;
}
const number = (n?: number | null, digits = 1) =>
  n == null ? "—" : n.toFixed(digits);
function status(s?: Sample) {
  if (!s) return "Out of range";
  if (s.state === "corrected") return "Corrected";
  if (s.reidentified) return "ReID match";
  if (s.state === "rf-confirmed") return "RF confirmed";
  if (s.state === "bidirectional") return "Bidirectional";
  if (s.state === "lost" && !s.recovery) return "Lost";
  if (!s.observed)
    return s.recovery
      ? "RF candidate"
      : s.state === "candidate"
        ? "Candidate"
        : "Predicted";
  return s.state === "initialized"
    ? "Start"
    : s.state === "reacquired"
      ? "Reacquired"
      : "Observed";
}
function summarize(samples: Sample[]) {
  const gaps: { from: number; to: number }[] = [];
  const matches: number[] = [];
  let missing = 0,
    candidates = 0;
  for (const s of samples) {
    if (s.reidentified) matches.push(s.frame);
    if (s.observed) continue;
    missing++;
    if (s.recovery) candidates++;
    const prev = gaps.at(-1);
    if (prev && prev.to + 1 === s.frame) prev.to = s.frame;
    else gaps.push({ from: s.frame, to: s.frame });
  }
  return { gaps, missing, candidates, matches };
}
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
  seek,
  onCar,
  rename,
  locked,
  rf,
  calibrate,
  recover,
  retry,
  reselect,
  canReselect,
}: Props) {
  const [details, setDetails] = useState(false);
  const { stats, samples } = car;
  const { gaps, missing, candidates, matches } = useMemo(
    () => summarize(samples),
    [samples],
  );
  const idx = frame - (samples[0]?.frame ?? 0),
    s = samples[idx];
  const nextMatch = matches.find(n => n > frame) ?? matches[0];
  const speed = s?.observed ? s.speed : null;
  const max = stats.top_speed ? Math.ceil(stats.top_speed / 5) * 5 : 0;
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
  const lastGood = target && Math.max(result.start_frame, target.from - 1);
  const from = Math.max(0, Math.min(idx - 3, samples.length - 7));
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
          <button type="button" className="icon-btn" title="Rename car"
            aria-label="Rename car" onClick={rename} disabled={locked}>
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
          {xy("Ground · m", s?.world?.[0], s?.world?.[1], 2)}
          {s?.recovery && (
            <div className="candidate">
              {xy(s.state === "rf-confirmed" ? "RF match · px" : "Candidate · px", s.recovery.x, s.recovery.y)}
            </div>
          )}
          <div className="frame-table">
            <div className="tr">
              <span>Frame</span>
              <span>Status</span>
              <span title="RF-DETR detection confidence">RF score</span>
              <span>km/h</span>
            </div>
            {samples.slice(from, from + 7).map((row) => (
              <button
                className="tr"
                aria-current={row.frame === frame}
                key={row.frame}
                onClick={() => seek(row.frame)}
              >
                <span>{row.frame}</span>
                <span>{status(row)}</span>
                <span>
                  {row.recovery ? number(row.recovery.score * 100) + "%" : "—"}
                </span>
                <span>{number(row.observed ? row.speed : null)}</span>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <>
          <div className="readout">
            <div className="line">
              <span>Current speed</span>
              <span className={"observed" + (!s?.observed ? " pending" : "")}>
                <i />
                {status(s)}
              </span>
            </div>
            <div className="speed">
              <strong>{number(speed)}</strong>
              <em>km/h</em>
              {result.calibration && (
                <span
                  className="tangent"
                  data-phase={s?.phase}
                  title="Tangential acceleration estimated from consecutive track positions"
                >
                  {s?.phase === "accel"
                    ? "Accelerating"
                    : s?.phase === "decel"
                      ? "Slowing"
                      : s?.phase === "steady"
                        ? "Steady"
                        : "No trend"}
                  <b>
                    {s?.accel != null && s.accel > 0 ? "+" : ""}
                    {number(s?.accel)} m/s²
                  </b>
                </span>
              )}
            </div>
            {result.calibration ? (
              <>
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
              </>
            ) : (
              <button
                className="set-scale"
                disabled={locked}
                onClick={calibrate}
              >
                <Ruler size={15} />
                Calibrate to see speed <ArrowRight size={14} />
              </button>
            )}
          </div>
          {result.bird && <GMeter samples={samples} frame={frame} fps={fps} />}
          <div className="metrics">
            {readout("Avg. speed", Timer, number(stats.average_speed), "km/h")}
            {readout("Top speed", Gauge, number(stats.top_speed), "km/h")}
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
        {matches.length > 0 && (
          <div className="line">
            <span>{matches.length} ReID {matches.length === 1 ? "match" : "matches"}</span>
            <button className="gap-jump" aria-label="Review ReID match"
              title="Jump to the next frame where this car was identified after a gap"
              onClick={() => seek(nextMatch)}>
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
                onClick={() =>
                  seek(frame === lastGood ? target.from : lastGood)
                }
              >
                {frame === lastGood ? "View gap" : "Before gap"}
                <ArrowRight size={13} />
              </button>
            </div>
            <div className="actions">
              <button
                disabled={locked}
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
          disabled={!rf || locked || !missing}
          title={
            !rf
              ? "Check the recovery options under Track"
              : !missing
                ? "No gaps to scan"
                : "Review missing frames using the recovery options under Track"
          }
          onClick={recover}
        >
          <ScanSearch size={15} />
          {result.recovery ? "Rescan gaps" : "Scan gaps"}
        </button>
      </div>
    </aside>
  );
}
