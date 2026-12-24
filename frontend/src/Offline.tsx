import { ReplayDisplay, useReplayDisplay } from "./replay/ReplayDisplay";
import { useMemo } from "react";
import { useRecordingPlayback } from "./replay/useRecordingPlayback";
import { displaySpeed } from "./replay/speedColors";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Download,
  Film,
  ScanSearch,
} from "lucide-react";
import type { Video, Result } from "./types";
import CarRecords from "./replay/CarRecords";
import { reading, TelemetryCar, TelemetryMetrics, TrackingCoverage } from "./replay/Telemetry";
import { sampleAtFrame } from "./replay/paths";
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
  const {
    frame, setFrame, playing, setPlaying, rate, setRate, seek,
    focus: car = result.cars[0], focusCar, selectedLap: lap, selectLap,
  } = useRecordingPlayback(video, result, () =>
    result.cars[0].samples.find((s) => s.g_total != null)?.frame ?? result.start_frame,
  );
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
            {...{ video, frame, setFrame, playing, setPlaying, seek, result, rate, setRate }}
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
            active={car.id}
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
              <TelemetryCar cars={result.cars} car={car} onCar={focusCar} />
            </div>
            {!result.calibration ? (
              records
            ) : (
              <>
                <div className="readout">
                  <p>Current speed</p>
                  <div className="speed">
                    <strong>{reading(displaySpeed(sample?.observed ? sample.speed : null, unit))}</strong>
                    <em>{unit}</em>
                  </div>
                </div>
                {overhead && (
                  <GMeter samples={car.samples} frame={frame} fps={fps} />
                )}
                <TelemetryMetrics car={car} offline />
              </>
            )}
            <div className="quality">
              <TrackingCoverage car={car} />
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
