import { useEffect, useRef, useState, useMemo } from "react";
import {
  Play,
  Pause,
  StepBack,
  StepForward,
  ZoomIn,
  ZoomOut,
  Route,
  Scan,
} from "lucide-react";
import type {
  Car,
  Cal,
  Point,
  Result,
  ResultCar,
  Sample,
  Video,
} from "../types";

export type Mode = "review" | "select" | "scale" | "finish";
type Props = {
  previewUrl?: string;
  video: Video;
  frame: number;
  playing: boolean;
  setFrame: (n: number) => void;
  setPlaying: (p: boolean) => void;
  seek: (n: number) => void;
  mode: Mode;
  result: Result | null;
  focus?: ResultCar;
  cars: Car[];
  start: number;
  cal: Cal;
  click: (p: Point) => void;
  active: number;
  disabled: boolean;
};
const shades = [
  "#55f1d6",
  "#98c5ff",
  "#f9a8d4",
  "#bfadff",
  "#fdf48c",
  "#ffa68d",
];
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
function traces(samples: Sample[]) {
  let d = "",
    last = -2;
  const dots: Point[] = [];
  const holes: { start: number; end: number }[] = [];
  for (const s of samples) {
    if (s.observed) {
      d +=
        (last === s.frame - 1 ? "L" : "M") +
        s.x.toFixed(1) +
        " " +
        s.y.toFixed(1);
      last = s.frame;
    } else {
      if (s.recovery) dots.push([s.recovery.x, s.recovery.y]);
      const tail = holes.at(-1);
      if (tail?.end === s.frame - 1) tail.end = s.frame;
      else holes.push({ start: s.frame, end: s.frame });
    }
  }
  return { d, dots, holes };
}
const coords = (p: Point[]) => p.map((v) => v.join(",")).join(" ");
function Box({
  box,
  color,
  name,
  dashed = false,
  unit,
}: {
  box: number[];
  color: string;
  name: string;
  dashed?: boolean;
  unit: number;
}) {
  const [x, y, w, h] = box,
    pad = 4 * unit;
  const lx = Math.max(x - pad, 0),
    ly = y > 36 * unit ? y - 32 * unit : y + h + 8 * unit;
  return (
    <g>
      <rect
        x={x - pad}
        y={y - pad}
        width={w + 2 * pad}
        height={h + 2 * pad}
        fill="none"
        rx={3 * unit}
        stroke="#061e29"
        strokeOpacity={0.8}
        strokeWidth={5 * unit}
      />
      <rect
        x={x - pad}
        y={y - pad}
        width={w + 2 * pad}
        height={h + 2 * pad}
        fill="none"
        rx={3 * unit}
        stroke={color}
        strokeWidth={2.5 * unit}
        strokeDasharray={dashed ? "8 6" : undefined}
      />
      <rect
        x={lx}
        y={ly}
        rx={4 * unit}
        width={(name.length * 7.2 + 15) * unit}
        height={23 * unit}
        fill={color}
      />
      <text
        x={lx + 7 * unit}
        y={ly + 16 * unit}
        fontSize={12 * unit}
        fontWeight={750}
        fontFamily="Consolas, monospace"
        fill="#0b232d"
      >
        {name}
      </text>
    </g>
  );
}
export default function TrackPlayer({
  previewUrl,
  video: v,
  frame,
  playing,
  setPlaying,
  setFrame,
  seek,
  mode,
  result,
  focus,
  cars,
  start,
  cal,
  click,
  active,
  disabled,
}: Props) {
  const el = useRef<HTMLVideoElement>(null);
  const [ready, setReady] = useState(false),
    [fallback, setFallback] = useState(false);
  const [rate, setRate] = useState(0.5),
    [lines, setLines] = useState(true),
    [zoom, setZoom] = useState(false),
    [boxes, setBoxes] = useState(true);
  const last = v.frames - 1,
    base = "/api/videos/" + v.id;
  const { d, dots, holes } = useMemo(
    () => traces(focus?.samples ?? []),
    [focus],
  );
  const s = focus?.samples[frame - (result?.start_frame ?? 0)];
  const center = s?.recovery ?? s,
    review = mode === "review";
  const scale = zoom && review && center ? 2.4 : 1;
  const unit = v.width / 930 / scale;
  const pan = (val: number, size: number) =>
    clamp(50 - ((scale * val) / size) * 100, 100 - 100 * scale, 0);
  const transform =
    center && scale > 1
      ? "translate(" +
        pan(center.x, v.width) +
        "%," +
        pan(center.y, v.height) +
        "%) scale(" +
        scale +
        ")"
      : "none";
  useEffect(() => {
    const movie = el.current;
    if (!movie || !ready || fallback) return;
    movie.playbackRate = rate;
    if (!playing) {
      movie.pause();
      const time = (frame + 0.2) / v.fps;
      if (Math.abs(movie.currentTime - time) > 0.13 / v.fps)
        movie.currentTime = time;
    }
  }, [frame, playing, rate, ready, fallback, v.fps]);
  useEffect(() => {
    const movie = el.current;
    if (!movie || !ready || !playing || fallback) return;
    let stopped = false,
      handle = 0;
    const report = (time: number) => {
      if (!stopped) setFrame(clamp(Math.round(time * v.fps), 0, last));
    };
    const tick = (_: number, info: VideoFrameCallbackMetadata) => {
      if (stopped) return;
      report(info.mediaTime);
      handle = movie.requestVideoFrameCallback(tick);
    };
    const timer =
      typeof movie.requestVideoFrameCallback === "function"
        ? 0
        : window.setInterval(() => report(movie.currentTime), 25);
    if (!timer) handle = movie.requestVideoFrameCallback(tick);
    movie.play().catch((e) => {
      if (!stopped && e.name !== "AbortError") {
        setPlaying(false);
        setFallback(true);
      }
    });
    return () => {
      stopped = true;
      movie.pause();
      if (timer) clearInterval(timer);
      else movie.cancelVideoFrameCallback(handle);
    };
  }, [ready, playing, fallback, v.fps, last]);
  const play = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (frame === last) {
      setFrame(0);
      if (el.current) el.current.currentTime = 0;
    }
    setPlaying(true);
  };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        e.ctrlKey ||
        e.altKey ||
        e.metaKey ||
        e.shiftKey ||
        (e.target as HTMLElement)?.closest("input,select,textarea,button,a")
      )
        return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        seek(frame + (e.key === "ArrowRight" ? 1 : -1));
      }
      if (e.code === "Space" && (ready || fallback)) {
        e.preventDefault();
        play();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const [loaded, setLoaded] = useState(-1);
  useEffect(() => {
    if (!fallback || !playing || loaded !== frame) return;
    const wait = window.setTimeout(() => {
      if (frame >= last) setPlaying(false);
      else
        setFrame(
          Math.min(last, frame + Math.max(1, Math.round((v.fps * rate) / 12))),
        );
    }, 85);
    return () => clearTimeout(wait);
  }, [loaded, fallback, frame, playing, rate, last, v.fps]);
  return (
    <section className="player">
      <div className="screen" style={{ aspectRatio: v.width + "/" + v.height }}>
        <div className="scene" style={{ transform }}>
          {!fallback && (
            <video
              ref={el}
              src={previewUrl ?? base + "/preview"}
              preload="auto"
              playsInline
              muted
              onLoadedData={() => setReady(true)}
              onEnded={() => {
                setPlaying(false);
                setFrame(last);
              }}
              onError={() => {
                setFallback(true);
                setPlaying(false);
              }}
            />
          )}
          {previewUrl && fallback && (
            <p role="alert" style={{ color: "white", padding: "20px" }}>
              请用 Edge 或 Chrome 打开，当前浏览器无法解码 H.264 视频。
            </p>
          )}
          {!previewUrl && (!ready || fallback) && (
            <img
              src={base + "/frames/" + frame}
              alt="赛道原始帧"
              onLoad={() => setLoaded(frame)}
              onError={() => setPlaying(false)}
            />
          )}
          <svg
            className="overlay"
            viewBox={"0 0 " + v.width + " " + v.height}
            style={{ cursor: review ? "default" : "crosshair" }}
            onClick={(e) => {
              if (review || disabled || playing) return;
              const rect = e.currentTarget.getBoundingClientRect();
              click([
                clamp(
                  ((e.clientX - rect.left) * v.width) / rect.width,
                  0,
                  v.width - 1,
                ),
                clamp(
                  ((e.clientY - rect.top) * v.height) / rect.height,
                  0,
                  v.height - 1,
                ),
              ]);
            }}
          >
            {review && lines && (
              <>
                <path
                  d={d}
                  stroke="#082631"
                  opacity=".64"
                  strokeWidth={5 * unit}
                  fill="none"
                />
                <path
                  d={d}
                  stroke="#58f6d9"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  strokeWidth={2.5 * unit}
                  fill="none"
                />
                {dots.map(([x, y], i) => (
                  <circle
                    key={i}
                    cx={x}
                    cy={y}
                    r={3.2 * unit}
                    stroke="#5f3516"
                    strokeWidth={unit}
                    fill="#ffb442"
                  />
                ))}
              </>
            )}
            {review &&
              boxes &&
              result?.cars.map((car, i) => {
                const row = car.samples[frame - result.start_frame];
                if (!row) return null;
                const hit = row.recovery;
                return (
                  <g key={car.id} opacity={car.id === focus?.id ? 1 : 0.72}>
                    {row.observed ? (
                      <Box
                        unit={unit}
                        box={row.bbox}
                        color={
                          car.id === focus?.id ? shades[0] : shades[(i + 1) % 6]
                        }
                        name={car.name}
                      />
                    ) : (
                      <>
                        {!hit && (
                          <Box
                            unit={unit}
                            box={row.bbox}
                            name="PRED"
                            color="#d6e2ee"
                            dashed
                          />
                        )}
                        {hit && (
                          <Box
                            unit={unit}
                            box={hit.bbox}
                            color="#ffbf57"
                            name={"RF " + (hit.score * 100).toFixed(0) + "%"}
                            dashed
                          />
                        )}
                      </>
                    )}
                  </g>
                );
              })}
            {mode === "select" &&
              frame === start &&
              cars.map((c, i) => (
                <Box
                  key={c.id}
                  box={c.bbox}
                  name={c.name}
                  color={c.id === active ? shades[0] : shades[(i + 1) % 6]}
                  unit={unit}
                />
              ))}
            {(mode === "scale" || mode === "finish") && (
              <>
                <polygon
                  points={coords(cal.points)}
                  stroke="#60eed8"
                  strokeWidth={unit * 2}
                  fill="#29bda438"
                />
                <polyline
                  points={coords(cal.finish)}
                  stroke="#ffbb67"
                  fill="none"
                  strokeWidth={unit * 3}
                />
                {[...cal.points, ...cal.finish].map(([x, y], i) => (
                  <g key={i}>
                    <circle
                      cx={x}
                      cy={y}
                      r={5 * unit}
                      fill={i < cal.points.length ? "#58f6d9" : "#ffc36d"}
                      stroke="#142736"
                      strokeWidth={1.5 * unit}
                    />
                    <text
                      x={x + 7 * unit}
                      y={y - 9 * unit}
                      fontSize={15 * unit}
                      fontWeight={700}
                      stroke="#132932"
                      strokeWidth={3 * unit}
                      fill="white"
                      paintOrder="stroke"
                    >
                      {i < cal.points.length
                        ? i + 1
                        : i === cal.points.length
                          ? "A"
                          : "B"}
                    </text>
                  </g>
                ))}
              </>
            )}
          </svg>
        </div>
        {review && (
          <div className="hud">
            <span>F{String(frame).padStart(3, "0")}</span>
            <b />
            {(frame / v.fps).toFixed(3)} s
          </div>
        )}
        {review && focus && (
          <div className="layers">
            <button
              aria-label="轨迹线"
              title="轨迹线"
              aria-pressed={lines}
              onClick={() => setLines(!lines)}
            >
              <Route size={17} />
            </button>
            <button
              aria-label="跟踪框"
              title="跟踪框"
              aria-pressed={boxes}
              onClick={() => setBoxes(!boxes)}
            >
              <Scan size={17} />
            </button>
            <button
              aria-label="跟随放大"
              title="跟随放大"
              aria-pressed={zoom}
              onClick={() => setZoom(!zoom)}
            >
              {zoom ? <ZoomOut size={17} /> : <ZoomIn size={17} />}
            </button>
          </div>
        )}
      </div>
      <div className="controls">
        <div className="timeline">
          <div className="rail">
            <div style={{ width: (100 * frame) / Math.max(1, last) + "%" }} />
            {holes.map((g) => (
              <i
                key={g.start}
                style={{
                  left: (g.start / v.frames) * 100 + "%",
                  width: ((g.end - g.start + 1) / v.frames) * 100 + "%",
                }}
              />
            ))}
          </div>
          <input
            aria-label="视频进度"
            type="range"
            min={0}
            max={last}
            value={frame}
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <div className="transport">
          <button
            className="play"
            aria-label={playing ? "暂停" : "播放"}
            disabled={!ready && !fallback}
            onClick={play}
          >
            {playing ? (
              <Pause size={16} fill="currentColor" />
            ) : (
              <Play size={16} fill="currentColor" />
            )}
          </button>
          <button
            aria-label="上一帧"
            disabled={frame === 0}
            onClick={() => seek(frame - 1)}
          >
            <StepBack size={16} />
          </button>
          <button
            aria-label="下一帧"
            disabled={frame === last}
            onClick={() => seek(frame + 1)}
          >
            <StepForward size={16} />
          </button>
          <span className="time">
            {(frame / v.fps).toFixed(3)}{" "}
            <span>/ {v.duration.toFixed(2)} s</span>
          </span>
          <div className="key">
            <i />
            已观测
            <i />
            补检候选
          </div>
          <select
            aria-label="播放速度"
            value={rate}
            onChange={(e) => setRate(+e.target.value)}
          >
            {[0.1, 0.25, 0.5, 1, 2].map((r) => (
              <option key={r} value={r}>
                {r}×
              </option>
            ))}
          </select>
        </div>
      </div>
    </section>
  );
}
