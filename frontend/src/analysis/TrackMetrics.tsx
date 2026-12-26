import { memo, useState, useSyncExternalStore, type ReactNode } from "react";
import { num, sg } from "../format";
import { displaySpeed, type SpeedUnit } from "../replay/speedColors";
import { vehicleLabel } from "../vehicles/VehicleOptions";
import type { Metrics, Now, Row, RunLap } from "./metrics";

/** Readings that change with playback. A Live capture passes the list of its last status. */
export type Clock = { subscribe: (listener: () => void) => () => void; read: () => Now[] };
type Color = (car: string) => string | undefined;

type Props = {
  metrics: Pick<Metrics, "finish" | "lap_length" | "open">;
  /** The rows of vehicleRows(metrics). */
  rows: Row[];
  unit: SpeedUnit;
  now?: Now[] | Clock;
  color?: Color;
  /** The recording track or Stint that the page follows. */
  active?: string;
  openCar?: (row: Row) => void;
  /** Comparison color of each selected lap. */
  selected: ReadonlyMap<string, string>;
  /** Selects a lap for comparison. Without it the source has no comparable laps. */
  toggleLap?: (lap: RunLap) => void;
  /** False for a lap without distance data. */
  comparable?: (lap: RunLap) => boolean;
  limit?: number;
  openLap: (lap: RunLap) => void;
  /** The lap that the driver compares against. Without one, the fastest lap of the Run. */
  reference?: string;
  placeLine?: () => void;
};

const none: Now[] = [];
const idle: Clock = { subscribe: () => () => {}, read: () => none };

function Table({ title, note, columns, className = "", children }: {
  title: string;
  note?: ReactNode;
  columns: (string | [name: string, unit: string])[];
  className?: string;
  children: ReactNode;
}) {
  return <section aria-label={title}>
    <div className="metricHead"><h3>{title}</h3>{note}</div>
    <div className={"metricTable " + className} tabIndex={0} role="group" aria-label={title}>
      <table>
        <thead><tr>{columns.map((column) => {
          const [name, unit] = typeof column === "string" ? [column] : column;
          return <th key={name} scope="col"><span>{name}</span>{unit && <small>{unit}</small>}</th>;
        })}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  </section>;
}

function Name({ row, color }: { row: Row; color?: Color }) {
  const hue = color?.(row.cars[0]);
  return <>{hue && <i style={{ background: hue }} />}<span translate="no">{vehicleLabel(row.label)}</span></>;
}

const percent = (share: number | null) => num(share == null ? null : share * 100, 1);

const Cars = memo(function Cars({ rows, unit, length, color, active, openCar }: Pick<Props, "rows" | "unit" | "color" | "active" | "openCar"> & {
  length: number | null;
}) {
  return <Table title="Cars" className="runSummary" note={<small><span>Lap length</span> <b>{num(length, 1)}</b> m</small>}
    columns={["Car", "Laps", ["Last lap", "s"], ["Best lap", "s"], ["Average lap", "s"], ["Consistency", "%"],
      ["Ideal lap", "s"], ["Peak speed", unit], ["Average speed", unit], ["Distance tracked", "m"], "Peak G",
      ["Observed", "%"]]}>
    {rows.map((row) => <tr key={row.vehicle_id} className={active && row.cars.includes(active) ? "sel" : undefined}>
      <td>{openCar ? <button onClick={() => openCar(row)}><Name row={row} color={color} /></button>
        : <Name row={row} color={color} />}
        {row.flags.map((flag) => <small key={flag}>{flag}</small>)}</td>
      <td>{row.laps}</td>
      <td>{num(row.last)}</td>
      <td className="metricBest">{num(row.best)}</td>
      <td>{num(row.average)}</td>
      <td>{num(row.consistency, 1)}</td>
      <td>{num(row.ideal)}</td>
      <td>{num(displaySpeed(row.peak_speed, unit), 1)}</td>
      <td>{num(displaySpeed(row.average_speed, unit), 1)}</td>
      <td>{num(row.distance, 1)}</td>
      <td>{num(row.peak_g, 2)}</td>
      <td>{percent(row.observed)}</td>
    </tr>)}
  </Table>;
});

const Laps = memo(function Laps({ rows, color, selected, toggleLap, comparable, limit = Infinity, openLap, reference }: Pick<Props,
  "rows" | "color" | "selected" | "toggleLap" | "comparable" | "limit" | "openLap" | "reference">) {
  const [sorted, sort] = useState(false);
  const laps = rows.flatMap((row) => row.runLaps.map((lap) => ({ row, lap })));
  const spans = [...laps, ...rows.flatMap((row) => row.incomplete.map((lap) => ({ row, lap })))];
  if (sorted) spans.sort((a, b) => (a.lap.duration ?? Infinity) - (b.lap.duration ?? Infinity));
  else spans.sort((a, b) => rows.indexOf(a.row) - rows.indexOf(b.row) || a.lap.ordinal - b.lap.ordinal);
  const base = laps.find(({ lap }) => lap.id === reference) ??
    laps.reduce((best, item) => item.lap.duration < best.lap.duration ? item : best, laps[0]);
  const full = selected.size >= limit;
  return <Table title="Lap times" className="metricLaps" columns={["Select", "Car", "Lap", ["Time", "s"], ["S1", "s"], ["S2", "s"], ["S3", "s"],
    ["Gap", "s"], "Missed frames"]} note={base ? <>
      <small><span>{reference ? "Gap to the reference lap" : "Gap to the fastest lap"}</span>{" "}
        <b translate="no">{vehicleLabel(base.row.label)} · {base.lap.ordinal}</b></small>
      <button onClick={() => sort(!sorted)}>{sorted ? "Lap order" : "Sort by time"}</button>
    </> : <small>No complete laps</small>}>
    {spans.map(({ row, lap }) => {
      if (lap.duration == null) return <tr key={lap.id} data-lap={lap.id}>
        <td /><td><Name row={row} color={color} /></td><td>{lap.ordinal}</td>
        <td title="The car was lost for more than 0.4 s and can have passed the finish line unseen.">Incomplete</td>
        <td>—</td><td>—</td><td>—</td><td>—</td><td>{num(lap.missed, 0)}</td>
      </tr>;
      const hue = selected.get(lap.id);
      // The names of the car and the lap label both controls in either language.
      const name = "car:" + lap.id, number = "lap:" + lap.id;
      const labels = { "aria-labelledby": name + " " + number };
      return <tr key={lap.id} data-lap={lap.id} className={hue && "sel"}>
        <td><input type="checkbox" {...labels} checked={!!hue} style={{ accentColor: hue }}
          disabled={!toggleLap || comparable?.(lap) === false || (full && !hue)} onChange={() => toggleLap?.(lap)} /></td>
        <td id={name}><Name row={row} color={color} /></td>
        <td><button {...labels} id={number} onClick={() => openLap(lap)}>{lap.ordinal}</button></td>
        <td>{lap.estimated && <span role="img" aria-label="Estimated crossing" title="Estimated crossing">≈ </span>}
          <b>{num(lap.duration)}</b></td>
        {[0, 1, 2].map((k) => <td key={k}>{num(lap.sectors?.[k])}</td>)}
        <td>{lap === base!.lap ? <span>{reference ? "Reference" : "Best"}</span> : sg(lap.duration - base!.lap.duration)}</td>
        <td>{num(lap.missed, 0)}</td>
      </tr>;
    })}
  </Table>;
});

function Readings({ rows, unit, now, color }: Pick<Props, "rows" | "unit" | "now" | "color">) {
  const clock = Array.isArray(now) || !now ? idle : now;
  const playing = useSyncExternalStore(clock.subscribe, clock.read, clock.read);
  const readings = new Map((Array.isArray(now) ? now : playing).map((reading) => [reading.car, reading]));
  return <Table title="Now" className="metricNow" columns={["Car", "Current lap", ["Elapsed", "s"], ["Speed", unit], ["Acceleration", "m/s²"],
    "Long G", "Lat G", "Combined G"]}>
    {rows.map((row) => {
      const reading = row.cars.map((car) => readings.get(car)).find((item) => item?.lap != null || item?.speed != null);
      return <tr key={row.vehicle_id}>
        <td><Name row={row} color={color} /></td>
        <td>{num(reading?.lap, 0)}</td>
        <td>{num(reading?.elapsed)}</td>
        <td>{num(displaySpeed(reading?.speed, unit), 1)}</td>
        <td>{num(reading?.accel, 2)}</td>
        <td>{num(reading?.g_long, 2)}</td>
        <td>{num(reading?.g_lat, 2)}</td>
        <td>{num(reading?.g_total, 2)}</td>
      </tr>;
    })}
  </Table>;
}

/** Every measured value of a Run. A recording and a Live capture show the same columns. */
export default memo(function TrackMetrics({ metrics: { finish, lap_length, open }, rows, unit, now, color, active, openCar,
  placeLine, ...laps }: Props) {
  return <section className="trackMetrics" aria-label="Track metrics">
    <h2>Track metrics</h2>
    {(finish.default || !finish.placed) && <p className="metricNote" role="status">
      <span>{finish.default ? "Finish line chosen automatically at the entry of the longest straight."
        : open ? "Studio chooses a finish line once a car completes a circuit." : "No finish line is set. Lap times are unavailable."}</span>
      {placeLine && <button onClick={placeLine}>Place the line</button>}
    </p>}
    <Cars rows={rows} unit={unit} length={lap_length} color={color} active={active} openCar={openCar} />
    {!rows.length && <p>No timed cars</p>}
    <Laps rows={rows} color={color} {...laps} />
    <Readings rows={rows} unit={unit} now={now} color={color} />
  </section>;
});
