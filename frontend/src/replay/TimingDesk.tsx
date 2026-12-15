import { Braces, Download, FileSpreadsheet, Flag, Grid3X3, Pentagon, Route } from "lucide-react";
import Popup from "../Popup";
import type { Lap, Result, ResultCar } from "../types";
import { lapElapsed } from "./records";
import { carColor } from "./paths";
import {
  bestLap,
  gapAt,
  seconds,
  sectorDeltas,
  signed,
  trace,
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
  fps: number;
  locked: boolean;
  onLap: (car: number, lap?: Lap) => void;
  onCompare: (ref: LapRef) => void;
  onFinish?: () => void;
  onLimits?: () => void;
  onGrid?: () => void;
};

const key = (car: number, lap: number) => car + ":" + lap;

function LapSelect({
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
      {cars.map((car) => (
        <optgroup key={car.id} label={car.name}>
          {car.laps.map((lap) => {
            const id = key(car.id, lap.lap_number);
            return (
              id !== skip && (
                <option key={id} value={id}>
                  {car.name}, lap {lap.lap_number} · {seconds(lap.lap_time)}
                </option>
              )
            );
          })}
        </optgroup>
      ))}
    </select>
  );
}

export default function TimingDesk({
  result,
  base,
  focus,
  shown,
  selected,
  compare,
  frame,
  fps,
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
  const live =
    shown && mine && theirs && frame >= shown.start_frame && frame <= shown.end_frame
      ? gapAt(mine, theirs, lapElapsed(shown, frame, fps))
      : null;
  const isBest = shown && shown === bestLap(focus);
  const withLaps = result.cars.filter((c) => c.laps.length);
  return (
    <section className="timing-desk" aria-label="Lap timing">
      <div className="td-lap">
        <strong className="td-time">{shown ? seconds(shown.lap_time) : "—"}</strong>
        <div className="td-pick">
          <span>
            <i style={{ background: carColor(focus.id) }} />
            {shown
              ? (isBest && !selected ? "Best lap for " : `Lap ${shown.lap_number} for `) + focus.name
              : focus.name + " has no full lap yet"}
          </span>
          {withLaps.length > 0 && (
            <LapSelect
              cars={withLaps}
              label="Lap to show"
              value={shown ? key(focus.id, shown.lap_number) : ""}
              onChange={(car, lap) =>
                onLap(car, result.cars.find((c) => c.id === car)?.laps.find((l) => l.lap_number === lap))
              }
            />
          )}
        </div>
      </div>
      {mine && (
        <div className="td-sectors">
          {mine.sectors.map((t, i) => {
            const d = deltas[i];
            return (
              <div key={i} className="td-sector" data-trend={d == null ? undefined : d <= 0 ? "gain" : "loss"}>
                <span>Sector {i + 1}</span>
                <strong>{seconds(t)}</strong>
                {d != null && <small>{signed(d)}</small>}
              </div>
            );
          })}
        </div>
      )}
      {rival && rivalLap && shown && (
        <div className="td-compare">
          <span>
            Compared with
            {!mine && <b className={rivalLap.lap_time >= shown.lap_time ? "gain" : "loss"}>
              {" "}{signed(shown.lap_time - rivalLap.lap_time)} s
            </b>}
          </span>
          <LapSelect
            cars={withLaps}
            label="Lap to compare with"
            value={key(rival.id, rivalLap.lap_number)}
            skip={key(focus.id, shown.lap_number)}
            onChange={(car, lap) => onCompare({ car, lap })}
          />
        </div>
      )}
      {live != null && (
        <div className="td-live" data-trend={live <= 0 ? "gain" : "loss"} title="Gap to the compared lap at this moment">
          <span>Now</span>
          <strong>{signed(live)}</strong>
          <small>s</small>
        </div>
      )}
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
    </section>
  );
}
