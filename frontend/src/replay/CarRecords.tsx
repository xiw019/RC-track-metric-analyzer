import { memo, useMemo } from "react";
import type { CSSProperties } from "react";
import { Download, Flag, Play, Trophy } from "lucide-react";
import type { Result, ResultCar, Video, Lap } from "../types";
import { carColor, frameRange, sessionTrace } from "./paths";
import { carPathTable, lapTable, fastest, lapAt } from "./records";
import "./car-records.css";

type Props = {
  result: Result;
  video: Video;
  frame: number;
  focus: ResultCar;
  selected?: Lap;
  onCar: (id: number) => void;
  onLap: (lap?: Lap) => void;
  onFinish?: () => void;
};

function download(file: string, csv: string) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(
    new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }),
  );
  link.href = url;
  link.download = file + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

const LapRows = memo(function LapRows({
  car,
  current,
  lap,
  file,
  fps,
  onCar,
  onLap,
}: Pick<Props, "onCar" | "onLap"> & {
  car: ResultCar;
  current?: Lap;
  lap?: Lap;
  file: string;
  fps: number;
}) {
  return (
    <div className="cr-laps">
      {car.laps.map((l) => {
        const name = car.name + " lap " + l.lap_number;
        return (
          <div
            key={l.lap_number}
            className="cr-row"
            data-current={current === l}
          >
            <button
              type="button"
              aria-label={"Replay " + name}
              aria-pressed={l === lap}
              onClick={() => {
                onCar(car.id);
                onLap(l);
              }}
              title={name + " · F" + l.start_frame + " to F" + l.end_frame}
            >
              <Play size={12} fill="currentColor" /> L{l.lap_number}
              <strong>{l.lap_time.toFixed(3)} s</strong>
              {l.estimated ? (
                <small>Est.</small>
              ) : l.has_gaps ? (
                <small>{l.missing_frames ?? ""} missed</small>
              ) : null}
            </button>
            <button
              type="button"
              aria-label={"Download " + name + " trajectory CSV"}
              title="Download this lap as CSV"
              onClick={() =>
                download(file + "_L" + l.lap_number, carPathTable(car, fps, l))
              }
            >
              <Download size={13} />
            </button>
          </div>
        );
      })}
    </div>
  );
});

function Record({
  car,
  video,
  frame,
  selected,
  onCar,
  onLap,
  focus,
}: Omit<Props, "result"> & { car: ResultCar }) {
  const active = focus.id === car.id;
  const lap = active ? selected : undefined;
  const row = car.samples[frame - (car.samples[0]?.frame ?? 0)];
  const best = useMemo(() => fastest(car), [car]);
  const current = lapAt(car, frame, lap);
  const full = sessionTrace(car.samples).d;
  const segment = useMemo(
    () =>
      lap &&
      sessionTrace(frameRange(car.samples, lap.start_frame, lap.end_frame)).d,
    [car.samples, lap],
  );
  const number = String(car.id).padStart(2, "0");
  const file =
    "Car_" + number + "_" + car.name.replace(/[^\p{L}\p{N}]+/gu, "_");
  const coverage = (100 * car.stats.observed_fraction).toFixed(2) + "% tracked";
  return (
    <article
      className="cr-car"
      aria-label={car.name + " records"}
      data-focus={active}
      style={{ "--car": carColor(car.id) } as CSSProperties}
    >
      <div className="cr-head">
        <button
          className="cr-driver"
          type="button"
          onClick={() => onCar(car.id)}
          title={car.name}
        >
          <b>{number}</b>
          <strong>{car.name}</strong>
        </button>
        <button
          type="button"
          className="cr-download"
          title={"Download all frames for " + car.name}
          aria-label={"Download " + car.name + " trajectory CSV"}
          onClick={() => download(file, carPathTable(car, video.fps))}
        >
          <Download size={13} /> Path
        </button>
      </div>
      <div className="cr-summary">
        <svg
          role="img"
          aria-label={
            car.name +
            (lap ? " lap " + lap.lap_number : " full") +
            " trajectory"
          }
          viewBox={[-24, -24, video.width + 48, video.height + 48].join(" ")}
          fill="none"
        >
          <path
            stroke="var(--car)"
            opacity={lap ? 0.17 : 0.8}
            d={full}
            vectorEffect="non-scaling-stroke"
          />
          {segment && (
            <path
              d={segment}
              stroke="var(--car)"
              strokeWidth={1.6}
              vectorEffect="non-scaling-stroke"
            />
          )}
          {row?.observed && (
            <circle
              cx={row.x}
              cy={row.y}
              r={video.width * 0.032}
              fill="var(--car)"
              stroke="white"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        <div>
          <small>{coverage}</small>
          {best ? (
            <button
              type="button"
              className="cr-fast"
              onClick={() => {
                onCar(car.id);
                onLap(best);
              }}
              title={"Replay fastest lap for " + car.name}
            >
              <Trophy size={13} /> Best {best.lap_time.toFixed(3)} s
              {best.estimated ? " Est." : ""}
            </button>
          ) : (
            <small>No complete laps</small>
          )}
        </div>
      </div>
      {car.laps.length > 0 && (
        <LapRows
          car={car}
          current={current}
          lap={lap}
          file={file}
          fps={video.fps}
          onCar={onCar}
          onLap={onLap}
        />
      )}
    </article>
  );
}

export default function CarRecords({ result, onFinish, ...props }: Props) {
  const timed = result.cars.some((c) => c.laps.length > 0);
  const gate = (result.calibration ?? result.timing)?.finish.length === 2;
  return (
    <section className="car-records" aria-label="Car records">
      <div className="cr-title">
        <strong>Car records</strong>
        {props.selected && (
          <button type="button" onClick={() => props.onLap()}>
            Full session
          </button>
        )}
        {timed && (
          <button
            type="button"
            onClick={() =>
              download("Lap_times", lapTable(result.cars, props.video.fps))
            }
          >
            <Download size={14} /> Laps CSV
          </button>
        )}
      </div>
      <div className="cr-grid">
        {result.cars.map((car) => (
          <Record key={car.id} car={car} {...props} />
        ))}
      </div>
      <div className="cr-foot">
        {onFinish && (
          <button type="button" onClick={onFinish}>
            <Flag size={13} />
            {gate ? "Edit finish line" : "Add finish line"}
          </button>
        )}
        {timed
          ? "Select a time to replay a lap."
          : gate
            ? "Two passes in the same direction complete a lap."
            : "Mark a line across one lane to time laps."}
      </div>
    </section>
  );
}
