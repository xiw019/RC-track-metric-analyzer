import { Fragment, memo, useMemo, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import type { AnalysisChoice } from "../../activity/model";
import type { Mode } from "../../flow/navigation";
import { brakeStops, speedStops, speedTicks, trends } from "../../replay/speedColors.ts";
import type { Lap, Report, ReportState } from "./report";
import { num, sg } from "../../format.ts";
import { brakingPairs, vehicleRows } from "../metrics.ts";
import TrackMetrics from "../TrackMetrics.tsx";
import type { useMetrics } from "../useMetrics";

type Props = { desk: Report };
type DeskMetrics = Pick<ReturnType<typeof useMetrics>, "data" | "error" | "reload">;
type Shown = Props & { metrics?: DeskMetrics };
type Metric = [string, string, string, string, string];

const color = (value: string) => ({ "--c": value } as CSSProperties);
const chip = (value: string) => <span className="chip" style={color(value)} />;
const tint = (value: string, color: string) => <span style={{ color }}>{value}</span>;
const lapLabel = (lap: Lap) => "L" + lap.n + (lap.est ? " ≈" : lap.miss ? " *" : "");
const lapName = (desk: Report, car: number, lap: Lap) => desk.state.data.cars[car].name + " L" + lap.n;
const label = (desk: Report, i: number) => <>{chip(desk.cols[i])}{desk.state.data.cars[i].name}</>;

function Head({ children, sub }: { children: ReactNode; sub?: ReactNode }) {
  return <div className="head"><span>{children}</span><small>{sub}</small></div>;
}

function Tiles({ rows }: { rows: Metric[] }) {
  return <div className="pace">
    {rows.map(([key, value, unit, color, id]) => <div key={key}>
      <small>{key}</small><strong id={id} style={{ color }}>{value}</strong><i>{unit}</i>
    </div>)}
  </div>;
}

function Table({ columns, children, tight }: { columns: string[]; children: ReactNode; tight?: boolean }) {
  return <table className={tight ? "tight" : undefined}>
    <thead><tr>{columns.map((name) => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{children}</tbody>
  </table>;
}

function Switch({ labels, active, choose }: { labels: string[]; active: number; choose: (index: number) => void }) {
  return <div className="switch">{labels.map((name, i) =>
    <button key={name} className={active === i ? "on" : ""} onClick={() => choose(i)}>{name}</button>)}</div>;
}

function guidance({ data }: Report["state"]): [string, string, Mode] {
  if (!data.cars.length) return ["Choose the track and cars to start analysis.",
    data.hasCalibration ? "Choose cars" : "Track setup", data.hasCalibration ? "select" : "scale"];
  if (!data.hasCalibration) return ["Calibrate the track for speed and distance.", "Track setup", "scale"];
  if (!data.hasFinish) return ["Set a finish line to time laps.", "Place the line", "finish"];
  return [data.cars.some((car) => car.laps.length) ? "Some laps have incomplete distance data. All recorded times are shown."
    : "No car has a complete lap to analyze.", "Review tracking", "select"];
}

function Context({ desk, library }: Props & { library: AnalysisChoice[] }) {
  const { data, laps, selection, activeCar, unit, page } = desk.state;
  const count = selection.length;
  const comparing = page === 3;
  const [reason, action, mode] = guidance(desk.state);
  const title = data.basic || !comparing ? "Run overview" : count > 1 ? "Compare laps" : "Selected lap";
  return <div id="ctx" className="line">
    <select aria-label="Run" style={{ maxWidth: "24vw" }} value={data.key}
      onChange={(event) => desk.openRow(event.currentTarget.value)}>
      {library.map((item) => <option translate="no" key={item.id} value={item.id}>{item.name}</option>)}
    </select>
    <div className="vline" /><small>{title}</small>
    <div className="tools">
      <Switch labels={["km/h", "mph"]} active={Number(unit === "mph")} choose={desk.setUnits} />
      {!comparing && data.cars.length > 0 && <select aria-label="Active car" value={activeCar}
        onChange={(e) => desk.selectCar(Number(e.currentTarget.value))}>
        {data.cars.map((car, i) => <option key={car.id} value={i}>{car.name}</option>)}
      </select>}
      {data.basic ? <button className={action === "Review tracking" ? "flat" : "action"}
        title={reason} onClick={() => desk.leave(mode)}>{action}</button>
        : laps.rows.length > 1 && <button className="flat" onClick={desk.quickCompare}>
          {data.cars.length > 1 ? "Best per car" : laps.rows.length === 2 ? "Both laps" : "Fastest three"}
        </button>}
      {!comparing && count > 0 && <>
        <button className="flat" onClick={desk.clear}>Clear</button>
        <button className="action" onClick={() => desk.go(3)}>
          <span>{count === 1 ? "Analyze lap" : "Compare laps"}</span> · {count}
        </button>
      </>}
      {comparing && count > 1 && <>
        <button className="flat" onClick={() => desk.singleLap(selection[0].car, selection[0].lap, true)}>Focus only</button>
        <small>Reference</small>
        <select aria-label="Reference lap" value={1} onChange={(e) => desk.promote(selection[Number(e.currentTarget.value)], 1)}>
          {selection.map(({ car }, i) => <option key={i} value={i}>
            {lapName(desk, car, desk.selectedLap(i))} · {num(desk.selectedLap(i).total)}
          </option>)}
        </select>
      </>}
    </div>
  </div>;
}

function Transport({ desk }: Props) {
  const { page, data, rate, selection, distanceSync, boxes, follow } = desk.state;
  const comparing = page === 3;
  const simple = desk.simple();
  const Tag = simple ? "footer" : "div";
  return <Tag id={simple ? "foot" : "transport"} className="transport">
    <button id="play" className="action" onClick={desk.play}>▶　Play</button>
    <button className="flat" aria-label="Previous frame" onClick={() => desk.step(-1)}>◀Ⅰ</button>
    <button className="flat" aria-label="Next frame" onClick={() => desk.step(1)}>Ⅰ▶</button>
    <select aria-label="Playback speed" defaultValue={rate} onChange={(e) => desk.changeRate(Number(e.currentTarget.value))}>
      {[0.25, 0.5, 1, 2].map((v) => <option key={v} value={v}>{v}×</option>)}
    </select>
    <span id={comparing ? "elapsed" : "where"} />
    <input id="slider" aria-label="Position" type="range" min={comparing ? 0 : data.first}
      max={comparing ? 200 : data.last} step="any" onInput={(e) => desk.seek(e.currentTarget.valueAsNumber)} />
    {comparing && selection.length > 1 && <button className="flat on" onClick={() => desk.toggle("distanceSync")}>
      {distanceSync ? "Distance sync" : "Time sync"}
    </button>}
    {comparing && <button className={follow ? "flat on" : "flat"} onClick={() => desk.toggle("follow")}>Follow zoom</button>}
    <button className={boxes ? "flat on" : "flat"} onClick={() => desk.toggle("boxes")}>Tracking boxes</button>
  </Tag>;
}

function Plot({ id, desk }: Props & { id: "chart" | "map" }) {
  function scrub(event: PointerEvent<HTMLCanvasElement>) {
    const canvas = event.currentTarget as HTMLCanvasElement & {
      xq?: (x: number) => number; points?: [number, number][];
    };
    if (event.type === "pointerdown") canvas.setPointerCapture(event.pointerId);
    else if (!canvas.hasPointerCapture(event.pointerId)) return;
    const { offsetX, offsetY } = event.nativeEvent;
    if (canvas.xq) desk.seek(canvas.xq(offsetX));
    else if (canvas.points?.length) {
      const distances = canvas.points.map(([x, y]) => Math.hypot(x - offsetX, y - offsetY));
      desk.seek(distances.indexOf(Math.min(...distances)));
    }
  }
  return <figure><canvas id={id} className="interact" onPointerDown={scrub} onPointerMove={scrub} /></figure>;
}

function Camera({ id, name, color }: { id: string; name: string; color: string }) {
  return <figure><canvas id={id} /><span className="tag" style={{ color }}>{name}</span>
    <span className="readout" id={"r" + id} /></figure>;
}

function Expand() {
  return <button className="flat" onClick={(event) => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else event.currentTarget.closest(".stack")?.querySelector("figure")?.requestFullscreen?.().catch(() => {});
  }}>Expand</button>;
}

// The desk redraws on a command, so pass the state that changes the panel.
const Values = memo(function Values({ desk, metrics: { data, error, reload }, selection, activeCar, unit }: Props &
  Pick<ReportState, "selection" | "activeCar" | "unit"> & { metrics: DeskMetrics }) {
  const { basic, cars } = desk.state.data;
  const rows = useMemo(() => (data ? vehicleRows(data) : []), [data]);
  const selected = useMemo(() => new Map(selection.map((key, slot) => [desk.lapId(key), desk.co(slot)])), [desk, selection]);
  const actions = useMemo(() => {
    type Named = Parameters<Report["lapKey"]>[0];
    const aligned = ({ car, lap }: ReturnType<Report["lapKey"]>) => cars[car].laps[lap].aligned;
    return {
      color: (id: string) => desk.cols[desk.carIndex(id)],
      openCar: (row: { cars: string[] }) => desk.selectCar(desk.carIndex(row.cars[0])),
      openLap(lap: Named) {
        const key = desk.lapKey(lap);
        (aligned(key) ? desk.singleLap : desk.jumpToLap)(key.car, key.lap);
      },
      comparable: (lap: Named) => aligned(desk.lapKey(lap)),
      toggleLap: basic ? undefined : (lap: Named) => {
        const key = desk.lapKey(lap);
        desk.toggleLap(key.car, key.lap);
      },
      placeLine: () => desk.leave("finish"),
    };
  }, [desk, basic, cars]);
  const reference = selection[1] ?? selection[0];
  if (error || !data) return <section className="trackMetrics" aria-label="Track metrics">
    <h2>Track metrics</h2>
    {error ? <p role="alert"><span>{error.message}</span> <button className="flat" onClick={reload}>Retry</button></p>
      : <p role="status">Working…</p>}
  </section>;
  return <TrackMetrics metrics={data} rows={rows} unit={unit} now={desk.clock} active={cars[activeCar] && desk.carId(cars[activeCar])}
    selected={selected} reference={reference && desk.lapId(reference)} {...actions} />;
});

function Panel({ desk, metrics }: Shown) {
  const { selection, activeCar, unit } = desk.state;
  return metrics && <Values desk={desk} metrics={metrics} selection={selection} activeCar={activeCar} unit={unit} />;
}

function Basic({ desk, metrics }: Shown) {
  const { data, page, unit } = desk.state;
  const { cars, duration, fps, hasSpeed } = data;
  const focus = page === 2 && cars.length > 0;
  const bird = cars.length > 0 && !!data.image;
  return <main id="main" className="overview basic">
    <div className={bird && focus ? "media pair" : bird || focus ? "media solo" : "media"}>
      <div className="stack">
        <Head sub={num(duration, 1) + " s　 /　 " + num(fps, 1) + " fps"}>Camera</Head>
        <figure><canvas id="cam" /></figure>
      </div>
      {focus && <div className="stack"><Head>Car focus</Head>
        <div className="split focusGrid">
          {cars.map((car, i) => <Camera key={car.id} id={"focus" + i} name={car.name} color={desk.cols[i]} />)}
        </div>
      </div>}
      {bird && <div className="stack"><Head>Bird’s eye view</Head><figure><canvas id="bird" /></figure></div>}
    </div>
    <div className="detail"><span>{guidance(desk.state)[0]}</span></div>
    <Panel desk={desk} metrics={metrics} />
    {hasSpeed && <div className="stack timeline"><Head sub={unit}>Speed</Head><Plot desk={desk} id="chart" /></div>}
  </main>;
}

function selectedSlots(desk: Report) {
  return new Map(desk.state.selection.map((_, slot) => [desk.selectedLap(slot), slot]));
}

function LapCheck({ desk, i, j, slot }: Props & { i: number; j: number; slot?: number }) {
  return <input type="checkbox" aria-label={lapName(desk, i, desk.state.data.cars[i].laps[j])}
    checked={slot != null} style={{ accentColor: slot == null ? undefined : desk.co(slot) }}
    onClick={(e) => e.stopPropagation()} onChange={() => desk.toggleLap(i, j)} />;
}

function Potential({ desk }: Props) {
  const { data, activeCar: i } = desk.state;
  const { laps, ideal } = data.cars[i];
  const pb = laps[desk.state.laps.indices[i]];
  if (!pb || !ideal) return null;
  return <div className="stack">
    <Head sub={"Compared with best lap " + pb.n}>{label(desk, i)}　<span>Sector potential</span></Head>
    <div className="sectors"><Table tight columns={["Sector", "Best lap", "Fastest split", "From", "Potential"]}>
      {ideal.map(({ time, lap }, j) => {
        const delta = pb.sec![j] - time;
        const from = laps.findIndex((item) => item.n === lap);
        const inspect = delta > 0.0005 && laps[from]?.aligned ? () => desk.inspect(j, from) : undefined;
        return <tr key={j} className={inspect && "selectable"} onClick={inspect}>
          <td>{inspect ? <button>S{j + 1}</button> : "S" + (j + 1)}</td><td>{num(pb.sec![j])}</td><td>{num(time)}</td><td>L{lap}</td>
          <td>{inspect ? tint(num(delta), desk.A) : "—"}</td>
        </tr>;
      })}
    </Table></div>
  </div>;
}

function Overview({ desk, metrics }: Shown) {
  const { data, trackLayer, unit } = desk.state;
  return <main id="main" className="overview">
    <div className="media overviewMedia">
      <div className="stack"><Head sub={<Expand />}>Recorded video</Head><figure><canvas id="cam" /></figure></div>
      <div className="stack">
        <Head><Switch labels={["All lines", "Bird’s eye view", "Acceleration"]} active={trackLayer} choose={desk.setLayer} /></Head>
        <figure><canvas key={trackLayer} id={trackLayer === 1 ? "bird" : "map"} /></figure>
        <div className="legend">
          {trackLayer === 0 && "Dashed racing lines show tracking gaps"}
          {trackLayer === 1 && <>{speedTicks(data.ceiling, unit).map((value, i) =>
            <Fragment key={i}>{chip(speedStops[i])}{value}</Fragment>)} {unit}</>}
          {trackLayer === 2 && <>{chip(trends.decel.color)}Slowing　 {chip(trends.steady.color)}Steady　 {chip(trends.accel.color)}Acceleration</>}
        </div>
      </div>
      <div className="stack"><Head>G meter</Head><figure><canvas id="liveG" /></figure></div>
    </div>
    <Transport desk={desk} />
    {data.basic && <div className="detail"><span>{guidance(desk.state)[0]}</span></div>}
    <Panel desk={desk} metrics={metrics} />
    <div className="overviewTables">
      {data.cars.some((car) => car.laps.length) &&
        <div className="stack"><Head sub="Time in seconds">Lap progression</Head><figure><canvas id="pacegraph" /></figure></div>}
      <Potential desk={desk} />
    </div>
  </main>;
}

const channels = [[4, "Speed"], [0, "Time gap"], [5, "Acceleration"], [7, "Lat G"], [6, "Long G"]] as const;

function BrakingPoints({ desk }: Props) {
  const { selection, data, unit } = desk.state;
  const many = selection.length > 1;
  const rows = brakingPairs(desk.selectedLap(0).braking, many ? desk.selectedLap(1).braking : []);
  if (!rows.length) return null;
  const metres = (value: number) => num(value, 1) + " m";
  const speed = (value: number) => num(desk.speed(value), 1) + " " + unit;
  const show = (start: number) => () => desk.seek((start / data.length!) * 200);
  return <div className="stack">
    <Head sub="Slowing harder than 2 m/s²">Braking points</Head>
    <Table tight columns={["Point", "Distance", "Speed",
      ...many ? ["Reference", "Reference speed", "Difference"] : []]}>
      {rows.map(({ zone, reference }, i) => {
        const delta = reference && zone.start - reference.start;
        return <tr key={i} className="selectable" onClick={show(zone.start)}>
          <td><button>B{i + 1}</button></td>
          <td>{tint(metres(zone.start), desk.co(0))}</td><td>{speed(zone.speed)}</td>
          {many && <><td>{reference ? tint(metres(reference.start), desk.co(1)) : "—"}</td>
            <td>{reference ? speed(reference.speed) : "—"}</td>
            <td>{delta == null ? "—" : Math.abs(delta) < 0.05 ? "Same point"
              : <><span>{metres(Math.abs(delta))}</span> <span>{delta > 0 ? "later" : "earlier"}</span></>}</td></>}
        </tr>;
      })}
    </Table>
  </div>;
}

function Comparison({ desk }: Props) {
  const slots = selectedSlots(desk);
  const { data, selection, laps, unit } = desk.state;
  const many = selection.length > 1;
  const keys = desk.selectedChannels();
  const metrics: Metric[] = [
    ["Distance", "—", "m", desk.W, "dist"], ["Speed", "—", unit, desk.co(0), "speed"],
    ["Acceleration", "—", "m/s²", desk.W, "acc"], ["Lateral", "—", "g", desk.W, "lat"],
    ["Longitudinal", "—", "g", desk.W, "long"],
  ];
  if (many) metrics.push(["Time gap", "—", "s", desk.W, "gap"]);
  return <main id="main" className="analysis">
    <div className="lapRail">
      <div className="stack">
        <Head sub={selection.length + " / " + laps.rows.length}>Select lap</Head>
        <div className="block">{laps.rows.map(({ i, j, l }) => {
          const key = { car: i, lap: j };
          const slot = slots.get(l);
          const hue = slot == null ? desk.cols[i] : desk.co(slot);
          return <div key={i + "/" + j} className={slot === 0 ? "rowpick sel" : "rowpick"} style={color(hue)}>
            <LapCheck desk={desk} i={i} j={j} slot={slot} />
            <button className="pick" onClick={() => desk.promote(key, 0)}>
              <span>{slot != null && chip(hue)}{data.cars[i].name} {lapLabel(l)}</span>
              <strong>{num(l.total)}</strong>
            </button>
          </div>;
        })}</div>
      </div>
      {data.turns.length > 0 && <div className="stack"><Head>Jump to corner</Head>
        <div className="turns">{data.turns.map((turn, i) =>
          <button className="flat" key={i} onClick={() => desk.turn(i)}>{turn.name}</button>)}</div>
      </div>}
      <div className="stack"><Head>G meter</Head><figure><canvas id="meter" /></figure></div>
    </div>
    <div className="lapBody">
      <div className={many ? "media pair" : "media solo"}>
        {(many ? [1, 0] : [0]).map((i) => <div key={i} className="stack">
          <Head sub={<Expand />}>{i ? "Reference" : "Focus lap"}</Head>
          <Camera id={i ? "focusB" : "focusA"} color={desk.co(i)}
            name={lapName(desk, selection[i].car, desk.selectedLap(i))} />
        </div>)}
        <div className="stack"><Head sub={<><span id="where" /> <Expand /></>}>Racing lines</Head><Plot desk={desk} id="map" />
          <div className="legend">{selection.some((_, i) => desk.selectedLap(i).braking.length) && <>
            {brakeStops.map((stop) => <Fragment key={stop}>{chip(stop)}</Fragment>)}<span>Braking, light to hard</span></>}</div></div>
      </div>
      <Transport desk={desk} />
      <div className="parts">{[0, 1, 2, 3].map((j) => {
        const value = (i: number) => j === 3 ? desk.selectedLap(i).total : desk.selectedLap(i).sec![j];
        const delta = many ? value(0) - value(1) : 0;
        return <button id={"part" + j} key={j} onClick={() => desk.part(j)}>
          <b>{j === 3 ? "Whole lap" : "S" + (j + 1) + " ↗"}</b>
          {many && <>{tint(sg(delta) + " s", desk.tone(delta))}{tint(num(value(1)), desk.co(1))}</>}
          {tint(num(value(0)), desk.co(0))}
        </button>;
      })}</div>
      <Tiles rows={metrics} />
      <div className="stack">
        <Head sub={<div className="tools">{channels.map(([key, name]) => (many || key !== 0) &&
          <button key={key} className={keys.includes(key) ? "flat on" : "flat"} onClick={() => desk.channel(key)}>
            {name}
          </button>)}</div>}>Distance traces</Head>
        <div className="traces" style={{ "--rows": keys.length } as CSSProperties}><Plot desk={desk} id="chart" /></div>
      </div>
      <BrakingPoints desk={desk} />
    </div>
  </main>;
}

export type ExportKind = "laps" | "csv" | "json";

export default function ReportView({ desk, library, metrics, exportRun }: Shown & {
  library: AnalysisChoice[];
  exportRun?: (kind: ExportKind) => void;
}) {
  const { data, page } = desk.state;
  const second = data.basic ? 2 : 3, simple = desk.simple();
  const save = (kind: ExportKind) => () => {
    desk.halt();
    exportRun?.(kind);
  };
  return <div id="app">
    <header>
      <div className="brand"><i />RC TRACK STUDIO</div>
      <nav id="primary">
        <button className={page === 1 ? "on" : ""} onClick={() => desk.go(1)}>Run overview</button>
        <button className={page === second ? "on" : ""} onClick={() => desk.go(second)}>
          {data.basic ? "Replay" : "Lap Analysis"}
        </button>
      </nav>
      <div className="sp" />
      <nav className="secondary" id="tools">
        <button onClick={desk.runData}>Run data</button>
        {exportRun && <details onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) e.currentTarget.open = false;
        }}>
          <summary>Export</summary>
          <div onClick={(e) => { e.currentTarget.parentElement!.removeAttribute("open"); }}>
            <button disabled={!data.cars.some((car) => car.laps.length)} onClick={save("laps")}>
              Lap times <small>CSV</small>
            </button>
            <button onClick={save("csv")}>Frame data <small>CSV</small></button>
            <button onClick={save("json")}>Full analysis <small>JSON</small></button>
          </div>
        </details>}
        <button onClick={() => desk.leave("scale")}>Track setup</button>
        <button onClick={() => desk.leave("finish")}>Finish line</button>
        <button onClick={() => desk.leave("select")}>Tracking</button>
        <button data-language="" translate="no" onClick={desk.changeLanguage}>简体中文</button>
        <button className="back" onClick={desk.home}><span aria-hidden="true">← </span><span>Back to runs</span></button>
      </nav>
    </header>
    <Context desk={desk} library={library} />
    {simple ? <Basic desk={desk} metrics={metrics} /> : page === 1 ? <Overview desk={desk} metrics={metrics} /> : <Comparison desk={desk} />}
    {simple ? <Transport desk={desk} /> : <footer id="foot" />}
  </div>;
}
