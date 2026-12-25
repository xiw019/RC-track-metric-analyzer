import { memo, useEffect, useRef } from "react";
import { ApiError } from "../../api";
import { num } from "../../format";
import { trackMapUrl, type ReportOwner } from "../../library/recording";
import { drawCircuit, generateCircuit } from "../../replay/circuitLayer";
import { displaySpeed, type SpeedUnit } from "../../replay/speedColors";
import { useResource } from "../../useResource";
import { vehicleLabel } from "../../vehicles/VehicleOptions";
import { idealSectors, type Point, type Row, type RunLap, type Trace } from "../metrics";
import { useTraces } from "../useMetrics";
import { colors } from "./LapPicker";

type Pair = [x: number, y: number | null, first?: boolean];

/** An SVG path that breaks at a missing value and after a tracking gap. */
function line(points: Pair[], xy: (x: number, y: number) => number[]) {
  let pen = "M";
  return points
    .map(([x, y, first]) => {
      if (y == null) {
        pen = "M";
        return "";
      }
      const cmd = first ? "M" : pen;
      pen = "L";
      return cmd + xy(x, y).map((n) => n.toFixed(2)).join(" ");
    })
    .join("");
}

function Chart({ label, name, unit, series, end, x, marks = [], digits = 1 }: {
  label: string;
  name: string;
  unit: string;
  series: Pair[][];
  end: number;
  x: string;
  marks?: { name: string; distance: number }[];
  digits?: number;
}) {
  const values = series.flatMap((points) => points.flatMap((p) => p[1] ?? []));
  if (!values.length) return null;
  const low = Math.min(0, ...values), high = Math.max(0, ...values), span = high - low || 1;
  const px = (v: number) => 48 + (590 * v) / end, py = (v: number) => 160 - (142 * (v - low)) / span;
  return <div>
    <strong>{name}</strong> · <span translate="no">{unit}</span>
    <svg viewBox="0 0 660 192" aria-label={label}>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => <g key={f}>
        <line x1="48" x2="638" y1={160 - 142 * f} y2={160 - 142 * f} stroke="currentColor" opacity=".2" />
        <text x="40" y={164 - 142 * f} textAnchor="end">{num(Number((low + span * f).toFixed(digits)) || 0, digits)}</text>
        <text x={48 + 590 * f} y="182" textAnchor="middle">{(end * f).toFixed(1)}{x}</text>
      </g>)}
      {low < 0 && <line x1="48" x2="638" y1={py(0)} y2={py(0)} stroke="currentColor" opacity=".5" />}
      {marks.map((mark) => <g key={mark.name}>
        <line x1={px(mark.distance)} x2={px(mark.distance)} y1="18" y2="160" stroke="currentColor"
          strokeDasharray="3 4" opacity=".35" />
        <text x={px(mark.distance)} y="12" textAnchor="middle">{mark.name}</text>
      </g>)}
      {series.map((points, i) => <path key={i} d={line(points, (u, v) => [px(u), py(v)])} stroke={colors[i]} />)}
    </svg>
  </div>;
}

async function loadImage(src: string) {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
}

/** The circuit as in a replay, or the saved overhead picture when its tiles do not give a circuit. */
function TrackPicture({ url, trace }: { url: string; trace: Trace }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { data: image } = useResource(() => loadImage(url), url);
  const { width, height, circuit } = trace;
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!image || !ctx) return;
    ctx.clearRect(0, 0, width!, height!);
    const shape = circuit && generateCircuit({ ...circuit, image: url }, circuit.outer, image);
    if (shape) drawCircuit(ctx, shape);
    else {
      ctx.globalAlpha = 0.55;
      ctx.drawImage(image, 0, 0, width!, height!);
      ctx.globalAlpha = 1;
    }
  }, [image, url, circuit, width, height]);
  return <canvas ref={canvas} width={width} height={height} aria-hidden />;
}

function Paths({ owner, traces }: { owner: ReportOwner; traces: Trace[] }) {
  const [ref] = traces;
  const picture = !!ref.map && !!ref.view;
  const extent = Math.max(ref.width!, ref.height!);
  return <div className="runMap" style={{ aspectRatio: `${ref.width} / ${ref.height}` }}>
    {picture && <TrackPicture url={trackMapUrl(owner, ref.view!)} trace={ref} />}
    <svg className="runPath" viewBox={`0 0 ${ref.width} ${ref.height}`} aria-label="Lap paths">
      {!picture && ref.area?.length ? <polygon points={ref.area.join(" ")} fill="none" stroke="currentColor"
        opacity=".4" /> : null}
      {ref.finish?.length ? <polyline points={ref.finish.join(" ")} stroke="currentColor" strokeWidth={3} /> : null}
      {traces.map((trace, i) => <path key={i} stroke={colors[i]}
        d={line(trace.points.map((p: Point): Pair => [p[2], p[3], p[4]]), (u, v) => [u, v])} />)}
      {ref.aligned?.corners.map(({ name, at }) => <text key={name} x={at[0]} y={at[1]} textAnchor="middle"
        style={{ fontSize: extent / 40 }}>{name}</text>)}
    </svg>
  </div>;
}

/** Sector times of the selected laps, and what the car of the first one could gain. */
function Sectors({ laps, row }: { laps: RunLap[]; row?: Row }) {
  const ideal = row && idealSectors(row.runLaps);
  return <div className="runSectors">
    {laps.some((lap) => lap.sectors) && <table>
      <thead><tr><th>Lap</th><th>S1</th><th>S2</th><th>S3</th><th>Lap time</th></tr></thead>
      <tbody>{laps.map((lap, i) => <tr key={lap.id}>
        <td><i style={{ background: colors[i] }} /> <span translate="no">{vehicleLabel(lap.label)} · {lap.ordinal}</span></td>
        {[0, 1, 2].map((k) => <td key={k}>{num(lap.sectors?.[k])}</td>)}
        <td>{num(lap.duration)}</td>
      </tr>)}</tbody>
    </table>}
    {ideal && <table>
      <caption>Sector potential · <span translate="no">{vehicleLabel(row.label)}</span></caption>
      <thead><tr><th>Sector</th><th>Best lap</th><th>Fastest split</th><th>From</th><th>Potential</th></tr></thead>
      <tbody>{ideal.sectors.map(({ own, time, from }, k) => <tr key={k}>
        <td>S{k + 1}</td><td>{num(own)}</td><td>{num(time)}</td><td>L{from.ordinal}</td>
        <td>{own - time > 0.0005 ? num(own - time) : "—"}</td>
      </tr>)}</tbody>
    </table>}
  </div>;
}

function Charts({ traces, laps, unit }: { traces: Trace[]; laps: RunLap[]; unit: SpeedUnit }) {
  const aligned = traces.flatMap((trace) => trace.aligned ?? []);
  if (aligned.length < traces.length || traces.some((trace) => trace.view !== traces[0].view)) {
    const speeds = traces.map((trace) => trace.points.map((p): Pair =>
      [p[0], p[1] == null ? null : displaySpeed(p[1], unit), p[4]]));
    return speeds.some((points) => points.some((p) => p[1]))
      ? <Chart label="Speed by elapsed time" name="Speed" unit={unit} series={speeds} x="s"
          end={Math.max(...laps.map((lap) => lap.duration))} />
      : <p>No speed data</p>;
  }
  const { length, corners } = aligned[0];
  const chart = (label: string, name: string, unit: string, digits: number, read: (lap: typeof aligned[0]) => (number | null)[]) =>
    <Chart {...{ label, name, unit, digits }} marks={corners} end={length} x="m"
      series={aligned.map((lap) => read(lap).map((value, i): Pair => [length * i / 200, value]))} />;
  return <>
    {chart("Speed by distance", "Speed", unit, 1, (lap) =>
      lap.channels.speed.map((value) => value == null ? null : displaySpeed(value, unit)))}
    {aligned.length > 1 && chart("Time gap by distance", "Time gap", "s", 2, (lap) =>
      lap.time.map((value, i) => value - aligned[0].time[i]))}
    {chart("Acceleration by distance", "Acceleration", "m/s²", 1, (lap) => lap.channels.acceleration)}
    {chart("Lat G by distance", "Lat G", "g", 1, (lap) => lap.channels.lateral)}
    {chart("Long G by distance", "Long G", "g", 1, (lap) => lap.channels.longitudinal)}
  </>;
}

export default memo(function LapComparison({ owner, revision, rows, laps, unit, refresh }: {
  owner: ReportOwner;
  revision?: string;
  rows: Row[];
  laps: RunLap[];
  unit: SpeedUnit;
  refresh?: () => void;
}) {
  // Vehicle edits change the legend, never the selected observation or Stint.
  const { data, error, reload } = useTraces(owner, laps, revision);
  if (!laps.length)
    return <p>Select laps to compare their times, paths and speed.</p>;
  if (refresh && error instanceof ApiError && error.response.status === 409)
    return <p role="alert"><span>{error.message}</span> <button onClick={refresh}>Reload</button></p>;
  if (error) return <button onClick={reload}>Retry</button>;
  const best = Math.min(...laps.map((lap) => lap.duration));
  const ref = data?.[0];
  const compatible = ref?.width && data?.every((trace) =>
    trace.points.length && (data.length === 1 || (!!ref.view && trace.view === ref.view)));
  return <div className="runCharts">
    <div className="runLegend">
      {laps.map((lap, i) => <div key={lap.id}>
        <i style={{ background: colors[i] }} />
        <span translate="no">{vehicleLabel(lap.label)} · {lap.ordinal}</span>
        <b>{num(lap.duration)} s</b>
        {lap.estimated && <small>Estimated</small>}
        {lap.duration === best ? <small>Best lap</small> : <small>+{num(lap.duration - best)} s</small>}
      </div>)}
    </div>
    <Sectors laps={laps} row={rows.find((row) => row.runLaps.some((lap) => lap.id === laps[0].id))} />
    {!data ? <p role="status">Working…</p> : <>
      {compatible ? <Paths owner={owner} traces={data} />
        : <p>Path comparison requires samples from the same view.</p>}
      <Charts traces={data} laps={laps} unit={unit} />
    </>}
  </div>;
});
