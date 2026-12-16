import { memo, useCallback, useMemo } from "react";
import { Braces, Download, FileSpreadsheet, Flag, Grid3X3, Pentagon, Route, SkipForward } from "lucide-react";
import Popup from "../Popup";
import type { Lap, Result, ResultCar } from "../types";
import { carColor } from "./paths";
import {
  gapAt,
  seconds,
  sectorDeltas,
  sectorStart,
  signed,
  trace,
  traceFrame,
  traceSeconds,
  type LapRef,
} from "./chrono";
import "./timing-desk.css";

type Props = {
  result: Result;
  base: string;
  focus: ResultCar;
  shown?: Lap;
  selected?: Lap;
  compare?: LapRef;
  frame: number;
  locked: boolean;
  onInspect: (lap: Lap, elapsed: number) => void;
  onLap: (car: number, lap?: Lap) => void;
  onCompare: (ref: LapRef) => void;
  onFinish?: () => void;
  onLimits?: () => void;
  onGrid?: () => void;
};

const key = (car: number, lap: number) => car + ":" + lap;

export const LapSelect = memo(function LapSelect({
  cars,
  value,
  label,
  skip,
  onChange,
}: {
  cars: ResultCar[];
  value: string;
  label: string;
  skip?: string;
  onChange: (car: number, lap: number) => void;
}) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => {
        const [car, lap] = e.target.value.split(":").map(Number);
        onChange(car, lap);
      }}
    >
      {!value && <option value="" disabled>Choose a lap</option>}
      {cars.map((car) => (
        <optgroup key={car.id} label={car.name}>
          {car.laps.map((lap) => {
            const id = key(car.id, lap.lap_number);
            return (
              id !== skip && (
                <option key={id} value={id}>
                  {car.name}, lap {lap.lap_number} · {seconds(lap.lap_time)}{lap.estimated ? " Est." : ""}
                </option>
              )
            );
          })}
        </optgroup>
      ))}
    </select>
  );
});

export default function TimingDesk({
  result,
  base,
  focus,
  shown,
  selected,
  compare,
  frame,
  onInspect,
  locked,
  onLap,
  onCompare,
  onFinish,
  onLimits,
  onGrid,
}: Props) {
  const chrono = result.chrono;
  const rival = result.cars.find((c) => c.id === compare?.car);
  const rivalLap = rival?.laps.find((l) => l.lap_number === compare?.lap);
  const mine = shown && trace(chrono, { car: focus.id, lap: shown.lap_number });
  const theirs = trace(chrono, compare);
  const deltas = mine ? sectorDeltas(mine, theirs) : [];
  const elapsed = shown && traceSeconds(shown, frame);
  const live = mine && theirs && elapsed != null ? gapAt(mine, theirs, elapsed) : null;
  const gap = live ?? (shown && rivalLap ? shown.lap_time - rivalLap.lap_time : null);
  const withLaps = useMemo(() => result.cars.filter((c) => c.laps.length), [result.cars]);
  const allEstimated = useMemo(() => withLaps.length > 0 &&
    withLaps.every((c) => c.laps.every((l) => l.estimated)), [withLaps]);
  const chooseLap = useCallback((car: number, lap: number) =>
    onLap(car, withLaps.find((c) => c.id === car)?.laps.find((l) => l.lap_number === lap)),
  [onLap, withLaps]);
  const chooseRival = useCallback((car: number, lap: number) => onCompare({ car, lap }), [onCompare]);
  return (
    <section className="timing-desk" aria-label="Lap timing">
      <div className="td-lap">
        <strong className="td-time">{shown ? seconds(shown.lap_time) : "—"}</strong>
        <div className="td-pick">
          <span>
            <i style={{ background: carColor(focus.id) }} />
            {shown
              ? (!selected ? "Best lap for " : `Lap ${shown.lap_number} for `) + focus.name
              : focus.name + " has no full lap yet"}
          </span>
          {withLaps.length > 0 && (
            <LapSelect
              cars={withLaps}
              label="Lap to show"
              value={shown ? key(focus.id, shown.lap_number) : ""}
              onChange={chooseLap}
            />
          )}
        </div>
      </div>
      {mine && shown && (
        <div className="td-sectors">
          {mine.sectors.map((t, i) => {
            const d = deltas[i];
            const start = sectorStart(mine, i);
            const current = elapsed != null && frame >= traceFrame(shown, start) &&
              (i === mine.sectors.length - 1 || frame < traceFrame(shown, start + t));
            return (
              <button type="button" key={i} className="td-sector"
                aria-current={current ? "step" : undefined}
                title={`Pause at the start of sector ${i + 1}`}
                onClick={() => onInspect(shown, start)}
                data-trend={d == null ? undefined : d <= 0 ? "gain" : "loss"}>
                <span>Sector {i + 1} <SkipForward size={13} aria-hidden="true" /></span>
                <strong>{seconds(t)}</strong>
                {d != null && <small>{signed(d)}</small>}
              </button>
            );
          })}
        </div>
      )}
      {rival && rivalLap && shown && (
        <div className="td-compare">
          <span>
            Compared with
            {(!mine || !theirs) && <b className={rivalLap.lap_time >= shown.lap_time ? "gain" : "loss"}>
              {" "}{signed(shown.lap_time - rivalLap.lap_time)} s
            </b>}
          </span>
          <LapSelect
            cars={withLaps}
            label="Lap to compare with"
            value={key(rival.id, rivalLap.lap_number)}
            skip={key(focus.id, shown.lap_number)}
            onChange={chooseRival}
          />
        </div>
      )}
      {mine && theirs && gap != null && (
        <div className="td-live" data-trend={gap <= 0 ? "gain" : "loss"}>
          <span>{live == null ? "Lap gap" : "Now"}</span>
          <strong>{signed(gap)}</strong>
          <small>s</small>
        </div>
      )}
      <TimingActions {...{ base, locked, onFinish, onLimits, onGrid }} />
      {result.calibration && !chrono?.distance && allEstimated && (
        <div className="td-warning">
          <span>Every lap includes an estimated crossing. For sector times, place the line where cars stay in view.</span>
          {onFinish && (
            <button type="button" className="text-btn" disabled={locked} onClick={onFinish}>
              <Flag size={15} /> Move the finish line
            </button>
          )}
        </div>
      )}
    </section>
  );
}

export function TimingActions({
  base, locked, onFinish, onLimits, onGrid,
}: Pick<Props, "base" | "locked" | "onFinish" | "onLimits" | "onGrid">) {
  return (
    <div className="td-actions">
      <Popup
        name="track-menu"
        label={
          <>
            <Route size={16} />
            <span>Track</span>
          </>
        }
      >
        <button type="button" disabled={locked || !onFinish} onClick={onFinish}>
          <Flag size={17} />
          <span>
            Move the finish line
            <small>Lap times update at once</small>
          </span>
        </button>
        <button type="button" disabled={locked || !onLimits} onClick={onLimits}>
          <Pentagon size={17} />
          <span>
            Track limits
            <small>Mark where cars can drive</small>
          </span>
        </button>
        <button type="button" disabled={locked || !onGrid} onClick={onGrid}>
          <Grid3X3 size={17} />
          <span>
            Adjust the grid
            <small>If speeds look wrong</small>
          </span>
        </button>
      </Popup>
      <Popup
        name="downloads"
        label={
          <>
            <Download size={16} />
            <span>Export</span>
          </>
        }
      >
        <a href={"/api" + base + "/export/csv"} download>
          <FileSpreadsheet size={17} />
          Frame data <small>CSV</small>
        </a>
        <a href={"/api" + base + "/export/json"} download>
          <Braces size={17} />
          Full analysis <small>JSON</small>
        </a>
      </Popup>
    </div>
  );
}
