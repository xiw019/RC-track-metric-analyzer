import { Fragment, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import type { AnalysisChoice } from "../../activity/model";
import type { Mode } from "../../flow/navigation";
import { speedStops, speedTicks, trends } from "../../replay/speedColors.ts";
import type { Lap, Report } from "./report";
import { num, sg } from "./format.ts";

type Props = { desk: Report };
type Metric = [string, string | number, string?, string?, string?];

const color = (value: string) => ({ "--c": value } as CSSProperties);
const chip = (value: string) => <span className="chip" style={color(value)} />;
const tint = (value: string, color: string) => <span style={{ color }}>{value}</span>;
const lapLabel = (lap: Lap) => "L" + lap.n + (lap.est ? " ≈" : lap.miss ? " *" : "");
const lapName = (desk: Report, car: number, lap: Lap) => desk.state.data.cars[car].name + " L" + lap.n;
const label = (desk: Report, i: number) => <>{chip(desk.cols[i])}{desk.state.data.cars[i].name}</>;

function Head({ children, sub }: { children: ReactNode; sub?: ReactNode }) {
  return <div className="head"><span>{children}</span><small>{sub}</small></div>;
}

function Metrics({ rows }: { rows: Metric[] }) {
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

function guidance({ data, laps }: Report["state"]): [string, string, Mode] {
  if (!data.cars.length) return ["Choose the track and cars to start analysis.",
    data.hasCalibration ? "Choose cars" : "Track setup", data.hasCalibration ? "select" : "scale"];
  if (!data.hasCalibration) return ["Calibrate the track for speed and distance.", "Track setup", "scale"];
  if (!data.hasFinish) return ["Set a finish line to time laps.", "Place the line", "finish"];
  return [laps.rows.length < 2 ? "Two complete laps are needed for comparison."
    : "Some laps have incomplete distance data. All recorded times are shown.", "Review tracking", "select"];
}

function Context({ desk, library }: Props & { library: AnalysisChoice[] }) {
  const { data, selection, activeCar, unit, page } = desk.state;
  const count = selection.length;
  const comparing = page === 3;
  const [reason, action, mode] = guidance(desk.state);
  const title = data.basic ? "Run report" : !comparing ? "Run overview" : count > 1 ? "Compare laps" : "Selected lap";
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
        : <button className="flat" onClick={desk.quickCompare}>
          {data.cars.length > 1 ? "Best per car" : data.cars[0].laps.length === 2 ? "Both laps" : "Fastest three"}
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
  const Tag = data.basic ? "footer" : "div";
  return <Tag id={data.basic ? "foot" : "transport"} className="transport">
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

function Basic({ desk }: Props) {
  const { data, laps, activeCar, page, unit } = desk.state;
  const { cars, duration, frames, fps, hasSpeed } = data;
  const active = cars[activeCar];
  const replay = page === 2 && cars.length > 0;
  const wide = cars.length > 3;
  const observed = (i: number) => num(cars[i].stats.observed_fraction * 100, 1);
  const best = (i: number) => num(laps.best[i]);
  return <main id="main" className="basic" style={{ gridTemplateColumns: "1fr",
    gridTemplateRows: hasSpeed ? "auto 1fr minmax(132px,25%) auto" : "auto 1fr auto" }}>
    <Metrics rows={active ? [
      ["Speed", "—", unit, desk.cols[activeCar], "speed"],
      ["Peak", hasSpeed ? num(desk.speed(active.peak), 1) : "—", unit],
      ["Lap", "—", "", desk.W, "nowLap"],
      ["Best lap", best(activeCar), "s"],
      ["Observed", observed(activeCar), "%"],
    ] : [["Duration", num(duration, 1), "s"], ["Frames", frames], ["Frame rate", num(fps, 1), "fps"]]} />
    <div className="split" style={{ gridTemplateColumns: "1fr 35%", gridTemplateRows: "1fr" }}>
      {replay ? <div className="split" style={{ gridTemplateColumns: wide ? "1fr 31%" : "1fr 23%", gridTemplateRows: "1fr" }}>
        <div className="stack"><Head sub="Fading trail　 /　 0.8 s">Camera</Head><figure><canvas id="cam" /></figure></div>
        <div className="stack"><Head>Car focus</Head>
          <div className="split" style={{ flex: 1, gridTemplateColumns: wide ? "1fr 1fr" : "1fr",
            gridTemplateRows: "repeat(" + Math.ceil(cars.length / (wide ? 2 : 1)) + ",1fr)" }}>
            {cars.map((car, i) => <Camera key={car.id} id={"focus" + i} name={car.name} color={desk.cols[i]} />)}
          </div>
        </div>
      </div> : <div className="stack">
        <Head sub={num(duration, 1) + " s　 /　 " + num(fps, 1) + " fps"}>Camera</Head>
        <figure><canvas id="cam" /></figure>
      </div>}
      {replay && data.image ? <div className="stack">
        <Head>Bird’s eye view</Head><figure><canvas id="bird" /></figure>
      </div> : <div className="stack">
        <Head>Run report</Head>
        {cars.length > 0 && <Table tight columns={["Car", "Laps", "Best lap", "Observed"]}>
          {cars.map((car, i) => <tr key={car.id} className={i === activeCar ? "selectable sel" : "selectable"}
            style={color(desk.cols[i])} onClick={() => desk.selectCar(i)}>
            <td>{label(desk, i)}</td><td>{car.laps.length}</td><td>{best(i)}</td><td>{observed(i)}%</td>
          </tr>)}
        </Table>}
        <Head sub={laps.rows.length ? "Select a lap to jump" : ""}>Lap times</Head>
        <div className="block">{laps.rows.length ? <Table tight columns={["Car", "Lap", "Time", "Missed frames"]}>
          {laps.rows.map(({ i, j, l }) => <tr key={i + "/" + j} id={"lap" + i + "_" + j}
            className="selectable" style={color(desk.cols[i])} onClick={() => desk.jumpToLap(i, j)}>
            <td>{label(desk, i)}</td><td><button aria-label={lapName(desk, i, l)}>{l.n}</button>{l.est ? " ≈" : ""}</td><td>{num(l.total)}</td><td>{l.miss}</td>
          </tr>)}
        </Table> : <div className="note">No complete laps</div>}</div>
      </div>}
    </div>
    {hasSpeed && <div className="stack"><Head sub={unit}>Speed</Head><Plot desk={desk} id="chart" /></div>}
    <div className="detail"><span>{guidance(desk.state)[0]}</span></div>
  </main>;
}

function Summary({ desk, ideal }: Props & { ideal: number[] }) {
  const { data, laps, summaryOpen, unit } = desk.state;
  const multi = data.cars.length > 1;
  const open = multi && summaryOpen;
  const fastest = laps.order[0];
  const rows = (open ? laps.order : [fastest]).map((i) => {
    const car = data.cars[i];
    const metrics: Metric[] = [
      ["Timed laps", car.laps.length],
      ["Best lap", num(laps.best[i]), "s", i === fastest ? desk.A : desk.W],
      ["Average lap", num(car.average), "s"],
      ["Ideal lap", num(ideal[i]), "s", desk.G],
      ["Consistency", num(car.consistency, 1), "%"],
      ["Peak speed", num(desk.speed(car.peak), 1), unit],
      ["Average speed", num(desk.speed(car.stats.average_speed), 1), unit],
      ["Best lap speed", num(desk.speed(data.length! / laps.best[i] * 3.6), 1), unit],
      ["Distance tracked", num(car.stats.measured_distance, 1), "m"],
      ["Peak G", num(car.maxG, 2), "g"],
    ];
    return { i, metrics };
  });
  return <div className="summaryBar"><table className="summaryTable">
    <thead>
      <tr>
        <th className="groupLabel">{multi && !open && "Fastest car"}</th>
        <th className="groupLabel" colSpan={5}>Lap times</th>
        <th className="groupLabel" colSpan={5}><span>Speed and distance</span>
          <span className="summaryTools">
            <small>Lap length</small><b>{num(data.length, 1)}</b><i>m</i>
            {multi && <button className="flat summaryToggle" aria-expanded={open} onClick={() => desk.toggle("summaryOpen")}>
              {open ? <><span>Fastest car only</span> ▴</> : <><span>All cars</span> · {data.cars.length} ▾</>}
            </button>}
          </span>
        </th>
      </tr>
      <tr><th>Car</th>{rows[0].metrics.map(([name]) => <th key={name}>{name}</th>)}</tr>
    </thead>
    <tbody>{rows.map(({ i, metrics }) => <tr key={i} className={open && i === fastest ? "lead" : ""}>
      <td>{label(desk, i)}</td>
      {metrics.map(([name, value, unit, color]) => <td key={name}>
        <strong style={{ color: color ?? desk.W }}>{value}</strong><i>{unit}</i>
      </td>)}
    </tr>)}</tbody>
  </table></div>;
}

function selectedSlots(desk: Report) {
  return new Map(desk.state.selection.map((_, slot) => [desk.selectedLap(slot), slot]));
}

function LapCheck({ desk, i, j, slot }: Props & { i: number; j: number; slot?: number }) {
  return <input type="checkbox" aria-label={lapName(desk, i, desk.state.data.cars[i].laps[j])}
    checked={slot != null} style={{ accentColor: slot == null ? undefined : desk.co(slot) }}
    onClick={(e) => e.stopPropagation()} onChange={() => desk.toggleLap(i, j)} />;
}

function Potential({ desk, splits, ideal }: Props & { splits: number[]; ideal: number }) {
  const { data, activeCar: i } = desk.state;
  const { laps, consistency } = data.cars[i];
  const pb = laps[desk.state.laps.indices[i]];
  const spread = consistency == null && laps.length > 1
    ? num(Math.max(...laps.map((lap) => lap.total)) - pb.total) : "—";
  return <div className="stack">
    <Head sub={"Compared with best lap " + pb.n}>{label(desk, i)}　<span>Sector potential</span></Head>
    <div className="sectors"><Table tight columns={["Sector", "Best lap", "Fastest split", "From", "Potential"]}>
      {splits.map((time, j) => {
        const k = laps.findIndex((lap) => lap.sec![j] === time);
        const delta = pb.sec![j] - time;
        const inspect = delta > 0.0005 ? () => desk.inspect(j, k) : undefined;
        return <tr key={j} className={inspect && "selectable"} onClick={inspect}>
          <td>{inspect ? <button>S{j + 1}</button> : "S" + (j + 1)}</td><td>{num(pb.sec![j])}</td><td>{num(time)}</td><td>L{laps[k].n}</td>
          <td>{inspect ? tint(num(delta), desk.A) : "—"}</td>
        </tr>;
      })}
    </Table></div>
    <Metrics rows={[
      ["Best lap", num(pb.total), "s"], ["Ideal lap", num(ideal), "s"],
      ["Potential", num(pb.total - ideal), "s", desk.A],
      consistency == null ? ["Lap range", spread, "s"] : ["Consistency", num(consistency, 1), "%"],
    ]} />
  </div>;
}

function Overview({ desk }: Props) {
  const slots = selectedSlots(desk);
  const { data, activeCar, laps, trackLayer, unit, sorted } = desk.state;
  const splits = data.cars.map((car) =>
    [0, 1, 2].map((k) => Math.min(...car.laps.map((lap) => lap.sec![k]))));
  const ideal = splits.map((times) => times.reduce((sum, t) => sum + t, 0));
  return <main id="main" className="overview" style={{ gridTemplateColumns: "1fr", gridTemplateRows: "auto" }}>
    <Summary desk={desk} ideal={ideal} />
    <div className="media overviewMedia">
      <div className="stack"><Head sub={<Expand />}>Recorded video</Head><figure><canvas id="cam" /></figure></div>
      <div className="stack">
        <Head><Switch labels={["All lines", "Bird’s eye view", "Acceleration"]} active={trackLayer} choose={desk.setLayer} /></Head>
        <figure><canvas key={trackLayer} id={trackLayer === 1 ? "bird" : "map"} /></figure>
        <div className="legend">
          {trackLayer === 0 && "Dashed lines show tracking gaps"}
          {trackLayer === 1 && <>{speedTicks(data.ceiling, unit).map((value, i) =>
            <Fragment key={i}>{chip(speedStops[i])}{value}</Fragment>)} {unit}</>}
          {trackLayer === 2 && <>{chip(trends.decel.color)}Slowing　 {chip(trends.steady.color)}Steady　 {chip(trends.accel.color)}Acceleration</>}
        </div>
      </div>
      <div className="stack">
        <Head sub="Speed">Current cars</Head>
        <div className="drivers">{data.cars.map((car, i) =>
          <div key={car.id} className={i === activeCar && data.cars.length > 1 ? "driver on" : "driver"}>
            <b>{label(desk, i)}</b><strong id={"liveSpeed" + i} /><span id={"liveLap" + i} />
            <button className="flat" id={"jump" + i} onClick={() => {
              const lap = desk.lapIndexAt(i);
              if (lap >= 0) desk.singleLap(i, lap, true);
            }}>Analyze lap</button>
          </div>)}</div>
        <div className="liveG"><canvas id="liveG" /><div className="gRead">
          <small>Cornering</small><strong id="gLat">—</strong><span id="gTurn" />
          <small>Braking / acceleration</small><strong id="gLong">—</strong><span id="gPhase" />
        </div></div>
      </div>
    </div>
    <Transport desk={desk} />
    <div className="overviewTables">
      <div className="column">
        <div className="stack">
          <Head sub={<button className="flat" onClick={() => desk.toggle("sorted")}>
            {sorted ? "Lap order" : "Sort by time"}
          </button>}>Lap times</Head>
          <div className="block"><Table tight columns={["", "Car", "Lap", "Time", "S1", "S2", "S3", "Gap"]}>
            {(sorted ? laps.byTime() : laps.rows).map(({ i, j, l }) =>
              <tr key={i + "/" + j} id={"lap" + i + "_" + j} className="selectable"
                style={color(desk.cols[i])} onClick={() => desk.singleLap(i, j)}>
                <td><LapCheck desk={desk} i={i} j={j} slot={slots.get(l)} /></td>
                <td>{label(desk, i)}</td><td><button aria-label={lapName(desk, i, l)}>{lapLabel(l)}</button></td><td><b>{num(l.total)}</b></td>
                {l.sec!.map((t, k) => <td key={k}>{tint(num(t), t === splits[i][k] ? desk.G : desk.W)}</td>)}
                <td>{l.total === laps.minimum ? tint("Best", desk.G) : sg(l.total - laps.minimum)}</td>
              </tr>)}
          </Table></div>
          <div className="note">Personal best sector　 ·　 * Gaps　 ·　 ≈ Estimated</div>
        </div>
        <div className="stack">
          <Head sub="Ranked by best lap">Classification</Head>
          <div className="block"><Table columns={["Car", "Laps", "Best lap", "Gap", "Ideal", "Max " + unit]}>
            {laps.order.map((i, n) => <tr key={i} className={i === activeCar ? "selectable sel" : "selectable"}
              style={color(desk.cols[i])} onClick={() => desk.selectCar(i)}>
              <td>{label(desk, i)}</td><td>{data.cars[i].laps.length}</td>
              <td>{tint(num(laps.best[i]), n ? desk.W : desk.G)}</td>
              <td>{n ? sg(laps.best[i] - laps.minimum) : "—"}</td><td>{num(ideal[i])}</td>
              <td>{num(desk.speed(data.cars[i].peak), 1)}</td>
            </tr>)}
          </Table></div>
        </div>
      </div>
      <div className="column">
        <div className="stack"><Head sub="Time in seconds">Lap progression</Head><figure><canvas id="pacegraph" /></figure></div>
        <Potential desk={desk} splits={splits[activeCar]} ideal={ideal[activeCar]} />
      </div>
    </div>
  </main>;
}

const channels = [[4, "Speed"], [0, "Time gap"], [5, "Acceleration"], [7, "Lat G"], [6, "Long G"]] as const;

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
        <div className="stack"><Head sub={<span id="where" />}>Racing lines</Head><Plot desk={desk} id="map" /></div>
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
      <Metrics rows={metrics} />
      <div className="stack">
        <Head sub={<div className="tools">{channels.map(([key, name]) => (many || key !== 0) &&
          <button key={key} className={keys.includes(key) ? "flat on" : "flat"} onClick={() => desk.channel(key)}>
            {name}
          </button>)}</div>}>Distance traces</Head>
        <div className="traces" style={{ "--rows": keys.length } as CSSProperties}><Plot desk={desk} id="chart" /></div>
      </div>
    </div>
  </main>;
}

export type ExportKind = "laps" | "csv" | "json";

export default function ReportView({ desk, library, exportRun }: Props & {
  library: AnalysisChoice[];
  exportRun?: (kind: ExportKind) => void;
}) {
  const { data, page } = desk.state;
  const second = data.basic ? 2 : 3;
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
    {data.basic ? <Basic desk={desk} /> : page === 1 ? <Overview desk={desk} /> : <Comparison desk={desk} />}
    {data.basic ? <Transport desk={desk} /> : <footer id="foot" />}
  </div>;
}
