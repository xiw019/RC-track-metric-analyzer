import { useReplayDisplay } from "./ReplayDisplay";
import { displaySpeed } from "./speedColors";
import { useLayoutEffect, useMemo, useRef } from "react";
import type { CSSProperties, RefObject } from "react";
import { EyeOff } from "lucide-react";
import type { Lap, ResultCar, Video } from "../types";
import { fastest, lapAt, lapElapsed } from "./records";
import { cameraCrop, trackingStatus } from "./tracking";
import "./car-camera.css";

type Props = {
  car: ResultCar;
  color: string;
  selected: boolean;
  metric?: boolean;
  onCar: (id: number) => void;
  video: Video;
  frame: number;
  playing: boolean;
  source: RefObject<HTMLVideoElement | HTMLImageElement | null> | null;
  showSpeed: boolean;
  showClock: boolean;
  showBest: boolean;
  lap?: Lap;
};

export default function CarCamera({
  car,
  color,
  selected,
  metric,
  onCar,
  video,
  frame,
  playing,
  source,
  showSpeed,
  showClock,
  showBest,
  lap,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const row = car.samples[frame - (car.samples[0]?.frame ?? 0)];
  const tracked = row?.frame === frame && row.observed;
  const { unit } = useReplayDisplay();
  const speed = tracked && showSpeed ? displaySpeed(row.speed, unit) : null;
  const current = lapAt(car, frame, lap);
  const finalLap = car.laps.at(-1);
  const last = finalLap && frame > finalLap.end_frame ? finalLap : undefined;
  const best = useMemo(() => showBest && fastest(car), [showBest, car]);
  const time = current
    ? "L" +
      current.lap_number +
      "  " +
      lapElapsed(current, frame, video.fps).toFixed(3)
    : last
      ? "Last  " + last.lap_time.toFixed(3)
      : "Lap  —";
  const status = !tracked
    ? "Gap"
    : row.reidentified
      ? "ReID"
      : row.state === "reacquired"
        ? "Found"
        : "Track";

  useLayoutEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const { width, height } = ctx.canvas;
    const media = source?.current;
    const box = cameraCrop(car.samples, frame, video, metric ? 2.85 : undefined);
    if (!box || !media) {
      ctx.clearRect(0, 0, width, height);
      return;
    }
    // One decoder feeds all the cameras, including the original frame fallback.
    const paint = () => {
      const clip = media instanceof HTMLVideoElement;
      const ready = clip
        ? media.readyState >= 2 &&
          !media.seeking &&
          (playing || Math.floor(media.currentTime * video.fps) === frame)
        : media.complete && media.naturalWidth > 0;
      if (!ready) {
        ctx.clearRect(0, 0, width, height);
        return;
      }
      const scaleX =
        (clip ? media.videoWidth : media.naturalWidth) / video.width;
      const scaleY =
        (clip ? media.videoHeight : media.naturalHeight) / video.height;
      ctx.drawImage(
        media,
        box.x * scaleX,
        box.y * scaleY,
        box.width * scaleX,
        box.height * scaleY,
        0,
        0,
        width,
        height,
      );
    };
    paint();
    // A paused seek can finish after React has moved the playhead.
    if (media instanceof HTMLVideoElement && (!playing || media.seeking)) {
      media.addEventListener("seeked", paint);
      return () => media.removeEventListener("seeked", paint);
    }
  }, [source, car.samples, frame, video, playing, metric]);

  const number = String(car.id).padStart(2, "0");
  const label =
    number +
    " · " +
    car.name +
    " · " +
    trackingStatus(row) +
    (speed != null ? " · " + speed.toFixed(1) + " " + unit : "");
  return (
    <button
      type="button"
      className="car-camera"
      style={{ "--car": color } as CSSProperties}
      aria-pressed={selected}
      aria-label={"Select " + label}
      title={label}
      onClick={() => onCar(car.id)}
    >
      <span className="cc-content">
        <span className="cc-number">{number}</span>
        <span className="cc-name">{car.name}</span>
        <span className={tracked ? "cc-status" : "cc-status cc-gap"}>
          <span
            className={
              speed != null && status === "Track" ? "cc-extra" : undefined
            }
          >
            {status}
          </span>
          {speed != null && (
            <span className={status !== "Track" ? "cc-extra" : undefined}>
              {speed.toFixed(1)} <small>{unit}</small>
            </span>
          )}
        </span>
        <span className="cc-feed">
          <canvas ref={canvas} width={192} height={144} aria-hidden="true" />
          {!tracked && <EyeOff size={16} aria-hidden="true" />}
        </span>
      </span>
      {showClock && (
        <span className="cc-clock">
          <b>
            {time}
            {(current ?? last)?.estimated ? " Est." : ""}
          </b>
          {best && (
            <span>
              Best {best.lap_time.toFixed(3)}
              {best.estimated ? " Est." : ""}
            </span>
          )}
        </span>
      )}
    </button>
  );
}
