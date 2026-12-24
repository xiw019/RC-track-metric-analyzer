import { ReplayDisplay, useReplayDisplay } from "./replay/ReplayDisplay";
import { useCallback, useMemo, useState } from "react";
import { displaySpeed } from "./replay/speedColors";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChevronDown,
  Download,
  Film,
  ScanSearch,
} from "lucide-react";
import type { Video, Result, Lap } from "./types";
import CarRecords from "./replay/CarRecords";
import { carColor, sampleAtFrame } from "./replay/paths";
import RacePlayer from "./replay/RacePlayer";
import RaceCharts from "./replay/RaceCharts";
import BirdView from "./replay/BirdView";
import GMeter from "./replay/GMeter";
import "./pit.css";

const session = document.getElementById("session")!;
const payload = JSON.parse(session.textContent!);
session.remove();
const video: Video = payload.video,
  result: Result = payload.result;
const url = (blob: Blob) => URL.createObjectURL(blob);
const decode = (text: string) => {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
};
const media = url(
  new Blob(
    Array.from(document.querySelectorAll("script.clip"), (node) => {
      const chunk = decode(node.textContent!);
      node.remove();
      return chunk;
    }),
    { type: "video/mp4" },
  ),
);
const csv = url(new Blob([payload.csv], { type: "text/csv" }));
const data = url(
  new Blob([JSON.stringify(result)], { type: "application/json" }),
);
const overhead =
  result.bird && payload.overhead
    ? {
        ...result.bird,
        image: url(
          new Blob([decode(payload.overhead)], { type: "image/jpeg" }),
        ),
      }
    : undefined;
const fps = video.fps;

function Review() {
  const { unit } = useReplayDisplay();
  const [frame, setFrame] = useState(
      () => result.cars[0].samples.find((s) => s.g_total != null)?.frame ??
        result.start_frame,
    ),
    [playing, setPlaying] = useState(false),
    [active, setActive] = useState(result.cars[0].id);
  const car = result.cars.find((c) => c.id === active) ?? result.cars[0];
  const [lap, setLap] = useState<Lap>();
  const focusCar = useCallback((id: number) => {
    if (id === active) return;
    setLap(undefined);
    setActive(id);
  }, [active]);
  const selectLap = useCallback((next?: Lap) => {
    setLap(next);
    if (next) setFrame(next.start_frame);
    setPlaying(!!next);
  }, []);
  const records = (
    <CarRecords
      video={video}
      result={result}
      frame={frame}
      focus={car}
      selected={lap}
      onCar={focusCar}
      onLap={selectLap}
    />
  );
  const sample = sampleAtFrame(car.samples, frame);
  const candidate = useMemo(
    () => car.samples.find((s) => s.recovery),
    [car.samples],
  );
  function seek(n: number) {
    if (lap && (n < lap.start_frame || n > lap.end_frame)) setLap(undefined);
    setPlaying(false);
    setFrame(Math.max(0, Math.min(n, video.frames - 1)));
  }
  const metrics = car.stats;
  const entry = (label: string, value: string, unit: string) => (
    <div>
      <span>{label}</span>
      <strong>{value}</strong> <small>{unit}</small>
    </div>
  );
  return (
    <>
      <header className="mast">
        <div className="shell mast-inner">
          <div className="brand">
            <Film size={22} />
            <b>
              RC Track <span>Studio</span>
            </b>
          </div>
          <div className="divider" />
          <div
            style={{
              minWidth: 0,
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
            }}
          >
            {video.name.replace(/^[a-f0-9]{8}_/, "")}
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="command" style={{ flexWrap: "wrap", gap: 14 }}>
          <strong>Offline replay</strong>
          <div className="push" />
          <span className="format">
            {video.width} × {video.height} · {fps.toFixed(2)} fps ·{" "}
            {video.frames} frames
          </span>
          <a className="text-btn" download="MiniZ_Track.csv" href={csv}>
            <Download size={15} /> CSV
          </a>
          <a className="text-btn" download="MiniZ_Track.json" href={data}>
            JSON
          </a>
        </div>
        <div className={overhead ? "desk dual-review" : "desk"}>
          <RacePlayer
            {...{ video, frame, setFrame, playing, setPlaying, seek, result }}
            focus={car}
            onCar={focusCar}
            lap={lap}
            onExitLap={() => selectLap()}
            mode="review"
            previewUrl={media}
            cars={result.cars}
            start={result.start_frame}
            cal={
              result.calibration ?? {
                points: [],
                width: 0.5,
                height: 0.5,
                finish: [],
              }
            }
            click={() => {}}
            active={active}
            disabled={false}
          />
          {overhead && (
            <BirdView view={overhead} cars={result.cars} {...{ car, frame, fps, seek, lap }} />
          )}
          <aside className="pane inspector">
            <div className="line">
              <h2>
                <Activity size={18} /> Telemetry
              </h2>
              <div className="car-choose">
                <i style={{ background: carColor(car.id) }} />
                <select
                  aria-label="Select car for telemetry"
                  value={active}
                  onChange={(e) => focusCar(+e.target.value)}
                >
                  {result.cars.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <ChevronDown size={14} />
              </div>
            </div>
            {!result.calibration ? (
              records
            ) : (
              <>
                <div className="readout">
                  <p>Current speed</p>
                  <div className="speed">
                    <strong>
                      {sample?.observed
                        ? (displaySpeed(sample.speed, unit)?.toFixed(1) ?? "—")
                        : "—"}
                    </strong>
                    <em>{unit}</em>
                  </div>
                </div>
                {overhead && (
                  <GMeter samples={car.samples} frame={frame} fps={fps} />
                )}
                <div className="metrics">
                  {entry(
                    "Distance",
                    metrics.measured_distance?.toFixed(2) ?? "—",
                    "m",
                  )}
                  {entry(
                    "Avg. speed",
                    displaySpeed(metrics.average_speed, unit)?.toFixed(1) ?? "—",
                    unit,
                  )}
                  {entry(
                    "Top speed",
                    displaySpeed(metrics.top_speed, unit)?.toFixed(1) ?? "—",
                    unit,
                  )}
                  {entry("Full laps", String(car.laps.length), "")}
                </div>
              </>
            )}
            <div className="quality">
              <div className="line">
                <b>Tracking coverage</b>
                <strong>{(100 * metrics.observed_fraction).toFixed(1)}%</strong>
              </div>
              {overhead?.fit && (
                <p>
                  {overhead.fit.used} seam intersections ·{" "}
                  {overhead.fit.rms_cm.toFixed(1)} cm RMS
                </p>
              )}
              {candidate && (
                <button
                  className="text-btn"
                  onClick={() => seek(candidate.frame)}
                >
                  <ScanSearch size={16} /> First recovery candidate
                </button>
              )}
            </div>
          </aside>
        </div>
        {result.calibration && records}
        <RaceCharts {...{ car, frame, fps, seek, lap }} onLap={selectLap} />
        <footer className="foot">
          <span>{video.camera?.lens ?? "RC Track Studio"}</span>
          <span>Read-only replay · No connection required</span>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <ReplayDisplay><Review /></ReplayDisplay>,
);
