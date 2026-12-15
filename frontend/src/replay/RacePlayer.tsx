import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointer } from "react";
import {
  ChevronDown,
  LoaderCircle,
  Maximize,
  Minimize,
  Pause,
  Play,
  Repeat,
  Search,
  StepBack,
  StepForward,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  Car,
  Cal,
  GridInspection,
  Lap,
  Point,
  Result,
  ResultCar,
  Video,
} from "../types";
import { carColor, frameRange, sessionTrace, traces } from "./paths";
import "./race-player.css";
import CarCamera from "./CarCamera";
import { cameraTags, type Tag } from "./tracking";
import { lapElapsed } from "./records";
import AnalysisRange, { stamp, type RangeEditor } from "../analysis/AnalysisRange";
import {
  CameraHud,
  OverlayChooser,
  useCameraOverlays,
} from "./CameraOverlays";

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
  onCar: (id: number) => void;
  lap?: Lap;
  onExitLap?: () => void;
  cars: Car[];
  suggestions?: (Car["bbox"] | null)[];
  start: number;
  range?: RangeEditor;
  cal: Cal;
  gridPreview?: GridInspection;
  click: (p: Point) => void;
  onBox?: (bbox: Car["bbox"]) => void;
  active: number;
  disabled: boolean;
};
const clamp = (n: number, low: number, high: number) =>
  Math.max(low, Math.min(high, n));
const pad = (n: number, size = 2) => String(n).padStart(size, "0");
function boxBetween(a: Point, b: Point): Car["bbox"] {
  return [
    Math.min(a[0], b[0]),
    Math.min(a[1], b[1]),
    Math.abs(a[0] - b[0]),
    Math.abs(a[1] - b[1]),
  ].map(Math.round) as Car["bbox"];
}
function Box({
  box,
  tag,
  color,
  name,
  unit,
  width,
  dashed = false,
  highlight = true,
}: {
  box: number[];
  tag?: Tag;
  color: string;
  name: string;
  unit: number;
  width: number;
  dashed?: boolean;
  highlight?: boolean;
}) {
  const [x, y, w, h] = box;
  // Allow room for wider glyphs and keep long names clear of nearby cars.
  const limit = Math.min(144, width / unit - 14);
  let label = "", size = 0;
  for (const char of name) {
    const advance = char.codePointAt(0)! > 255 ? 12 : 6.9;
    if (size + advance > limit - 12) {
      label += "…";
      size += 12;
      break;
    }
    label += char;
    size += advance;
  }
  const labelWidth = tag ? 24 * unit : Math.min(width, (size + 14) * unit);
  const lx = tag ? tag.x - labelWidth / 2 : clamp(x, 0, width - labelWidth),
    ly = tag ? tag.y - 10 * unit : y > 27 * unit ? y - 25 * unit : y + h + 4 * unit;
  const corner = Math.min(6 * unit, w / 2, h / 2);
  const corners = tag
    ? [corner, w - 2 * corner, 2 * corner, h - 2 * corner,
        2 * corner, w - 2 * corner, 2 * corner, h - 2 * corner, corner].join(" ")
    : undefined;
  return (
    <g opacity={highlight || tag ? 1 : 0.78}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={tag ? 0 : 2 * unit}
        strokeDasharray={corners}
        fill="none"
        stroke="#090e10"
        strokeOpacity=".8"
        strokeWidth={4 * unit}
      />
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={tag ? 0 : 2 * unit}
        fill="none"
        stroke={color}
        strokeWidth={2 * unit}
        strokeDasharray={dashed ? [4 * unit, 3 * unit].join(" ") : corners}
      />
      {tag && (
        <line
          x1={tag.fromX} y1={tag.fromY} x2={tag.x} y2={tag.y}
          stroke={color} strokeWidth={1.5 * unit}
        />
      )}
      <rect
        x={lx}
        y={ly}
        width={labelWidth}
        height={20 * unit}
        rx={4 * unit}
        fill={color}
        stroke={tag ? "#10151d" : undefined}
        strokeWidth={unit}
      />
      <text
        x={lx + labelWidth / 2}
        textAnchor="middle"
        y={ly + 14 * unit}
        fontSize={11 * unit}
        fontWeight="750"
        fontFamily="var(--mono)"
        fill="#0d1012"
      >
        {label}
      </text>
    </g>
  );
}

type Selection = {
  origin: Point;
  cursor: Point;
  id: number;
  frame: number;
  mode: Mode;
};
type Stroke = ReactPointer<SVGSVGElement>;
export default function RacePlayer({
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
  onCar,
  lap,
  onExitLap,
  cars,
  suggestions,
  start,
  range,
  cal,
  gridPreview,
  click,
  onBox,
  active,
  disabled,
}: Props) {
  const root = useRef<HTMLElement>(null),
    el = useRef<HTMLVideoElement>(null),
    still = useRef<HTMLImageElement>(null),
    canvas = useRef<HTMLCanvasElement>(null),
    viewport = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false),
    [fallback, setFallback] = useState(false),
    [loaded, setLoaded] = useState(-1),
    [failed, setFailed] = useState(-1);
  const [layers, changeLayers] = useCameraOverlays();
  const [rate, setRate] = useState(0.5),
    [zoom, setZoom] = useState(false),
    [loop, setLoop] = useState(false);
  const [full, setFull] = useState(false),
    [theater, setTheater] = useState(false);
  const [lens, setLens] = useState(false),
    [drag, setDrag] = useState<Selection | null>(null);
  const [displayWidth, setDisplayWidth] = useState(900);
  const [previewRange, setPreviewRange] = useState(false);
  const interval = previewRange && playing ? range : undefined;
  useEffect(() => {
    if (!playing || !range) setPreviewRange(false);
  }, [playing, !!range]);
  const base = "/api/videos/" + v.id,
    review = mode === "review",
    clip =
      review &&
      lap &&
      lap.start_frame >= 0 &&
      lap.end_frame < v.frames &&
      lap.end_frame > lap.start_frame
        ? lap
        : undefined,
    first = clip?.start_frame ?? (review ? result?.start_frame ?? 0 : 0),
    last = clip?.end_frame ?? (review ? result?.end_frame ?? v.frames - 1 : v.frames - 1),
    bounded = !!clip || first > 0 || last < v.frames - 1,
    frameCount = last - first + 1;
  // Limit playback only. The full timeline stays available for trimming.
  const playFrom = interval?.start ?? first;
  const playUntil = interval?.end ?? last;
  const limited = !!interval || bounded;
  const rows = focus?.samples;
  const samples = useMemo(
    () => rows ? frameRange(rows, first, last) : [],
    [rows, first, last],
  );
  const { d, dots, holes } = sessionTrace(samples);
  const gapMarkers = useMemo(
    () =>
      holes.map((g) => (
        <i
          key={g.start}
          style={{
            left: (100 * (g.start - first)) / frameCount + "%",
            width: (100 * (g.end - g.start + 1)) / frameCount + "%",
          }}
        />
      )),
    [holes, first, frameCount],
  );
  const sample = focus?.samples[frame - (focus.samples[0]?.frame ?? 0)];
  const center =
    sample?.observed ? sample : sample?.recovery ?? (sample?.state === "lost" ? undefined : sample);
  const scale = zoom && review && center ? 2.4 : 1;
  const unit = v.width / displayWidth / scale;
  const pan = (value: number, size: number) =>
    clamp(50 - ((scale * value) / size) * 100, 100 - 100 * scale, 0);
  const panX = center && scale > 1 ? pan(center.x, v.width) : 0;
  const panY = center && scale > 1 ? pan(center.y, v.height) : 0;
  const transform =
    center && scale > 1
      ? "translate(" +
        panX +
        "%," +
        panY +
        "%) scale(" +
        scale +
        ")"
      : "none";
  const cameras = review && layers.cameras && result && result.cars.length > 1;
  const timed = !!result?.cars.some((car) => car.laps.length > 0);
  const gate = result?.timing?.finish ??
    (!result?.bird || result.bird.fixed ? result?.calibration?.finish : undefined);
  const tags = cameras && layers.boxes
    ? cameraTags(result.cars, frame, unit, {
        left: (-panX * v.width) / (100 * scale),
        top: (-panY * v.height) / (100 * scale),
        right: ((100 - panX) * v.width) / (100 * scale),
        bottom: ((100 - panY) * v.height) / (100 * scale),
      })
    : undefined;
  const preview = ready && !fallback,
    canPlay = preview || (fallback && !previewUrl && failed !== frame);
  const draft =
    drag &&
    drag.frame === frame &&
    drag.mode === mode &&
    mode === "select" &&
    onBox
      ? boxBetween(drag.origin, drag.cursor)
      : null;
  const editable = !review && !disabled && !playing;
  const inFrame = () =>
    preview
      ? !!el.current &&
        !el.current.seeking &&
        Math.floor(el.current.currentTime * v.fps) === frame
      : loaded === frame;
  // Keep the original timebase, even when replay is limited to a range or lap.
  useEffect(() => {
    if (bounded && (frame < first || frame > last)) seek(first);
  }, [frame, first, last, bounded]);
  useEffect(() => {
    const resize = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width) setDisplayWidth(entry.contentRect.width);
    });
    resize.observe(viewport.current!);
    const update = () => setFull(document.fullscreenElement === root.current);
    document.addEventListener("fullscreenchange", update);
    return () => {
      resize.disconnect();
      document.removeEventListener("fullscreenchange", update);
    };
  }, []);
  const fullscreen = async () => {
    if (theater) {
      setTheater(false);
      return;
    }
    if (full) {
      await document.exitFullscreen();
      return;
    }
    try {
      await root.current!.requestFullscreen();
    } catch {
      setTheater(true);
    }
  };
  useEffect(() => {
    const video = el.current;
    if (preview && video && video.playbackRate !== rate) video.playbackRate = rate;
  }, [preview, rate]);
  useEffect(() => {
    const video = el.current;
    if (!video || !preview) return;
    // Choosing an already playing lap again sets only the playhead. Keep
    // that restart distinct from ordinary frame notifications during play.
    const restarting = limited && frame === playFrom;
    if (!playing || restarting) {
      if (!playing && !video.paused) video.pause();
      const time = (frame + 0.2) / v.fps;
      if (Math.abs(video.currentTime - time) > (playing ? 1 : 0.13) / v.fps)
        video.currentTime = time;
    }
  }, [frame, playing, preview, v.fps, playFrom, limited]);
  useEffect(() => {
    const video = el.current;
    if (!video || !preview || !playing) return;
    let stopped = false,
      handle = 0;
    // Seek on a new play interval as the parent can change both lap and play
    // state in one render. Do not seek on every reported playback frame.
    if (
      limited &&
      (frame < playFrom ||
        frame >= playUntil ||
        Math.abs(video.currentTime * v.fps - frame) > 1)
    ) {
      const resume = frame >= playFrom && frame < playUntil ? frame : playFrom;
      video.currentTime = (resume + 0.2) / v.fps;
      setFrame(resume);
    }
    const report = (index: number) => {
      if (stopped || video.seeking) return;
      if (limited && index >= playUntil) {
        if (loop) {
          video.currentTime = (playFrom + 0.2) / v.fps;
          setFrame(playFrom);
        } else {
          video.pause();
          setFrame(playUntil);
          setPlaying(false);
        }
      } else {
        setFrame(clamp(index, playFrom, playUntil));
      }
    };
    const tick = (_: number, info: VideoFrameCallbackMetadata) => {
      if (stopped) return;
      report(Math.round(info.mediaTime * v.fps));
      handle = video.requestVideoFrameCallback(tick);
    };
    const timer =
      typeof video.requestVideoFrameCallback === "function"
        ? 0
        : window.setInterval(
            () => report(Math.floor(video.currentTime * v.fps)),
            25,
          );
    if (!timer) handle = video.requestVideoFrameCallback(tick);
    video.play().catch((e) => {
      if (!stopped && e.name !== "AbortError") {
        setPlaying(false);
        setFallback(true);
      }
    });
    return () => {
      stopped = true;
      video.pause();
      if (timer) clearInterval(timer);
      else video.cancelVideoFrameCallback(handle);
    };
  }, [preview, playing, v.fps, playFrom, playUntil, limited, loop]);
  useEffect(() => {
    if (!fallback || !playing || loaded !== frame) return;
    const step = Math.max(1, Math.round((v.fps * rate) / 12));
    const wait = window.setTimeout(
      () => {
        if (frame < playUntil) setFrame(Math.min(playUntil, frame + step));
        else if (loop) setFrame(playFrom);
        else setPlaying(false);
      },
      (1000 * step) / (v.fps * rate),
    );
    return () => clearTimeout(wait);
  }, [loaded, fallback, frame, playing, rate, loop, playFrom, playUntil, v.fps]);
  const play = () => {
    if (!canPlay) return;
    if (!playing && (frame >= last || frame < first)) {
      setFrame(first);
      if (el.current) el.current.currentTime = first / v.fps;
    }
    setPlaying(!playing);
  };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (theater && e.key === "Escape") {
        setTheater(false);
        return;
      }
      if (
        e.ctrlKey ||
        e.altKey ||
        e.metaKey ||
        e.shiftKey ||
        e.defaultPrevented ||
        drag ||
        (e.target as HTMLElement)?.closest(
          "input:not([type=range]),select,textarea,a,.recordings,[contenteditable=true],[role=dialog]",
        ) ||
        document.querySelector("dialog[open],[aria-modal=true]")
      )
        return;
      if (range && !disabled && !e.repeat) {
        if (e.key.toLowerCase() === "i" && frame < range.end)
          range.change(frame, range.end, frame);
        if (e.key.toLowerCase() === "o" && frame > range.start)
          range.change(range.start, frame, frame);
      }
      if ((e.target as HTMLElement)?.closest("input[type=range]")) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        seek(clamp(frame + (e.key === "ArrowRight" ? 1 : -1), first, last));
      }
      if (
        e.code === "Space" &&
        canPlay &&
        !(e.target as HTMLElement)?.closest("button")
      ) {
        e.preventDefault();
        if (!e.repeat) play();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  function point(e: Stroke): Point {
    const r = e.currentTarget.getBoundingClientRect();
    return [
      clamp(((e.clientX - r.left) * v.width) / r.width, 0, v.width - 1),
      clamp(((e.clientY - r.top) * v.height) / r.height, 0, v.height - 1),
    ];
  }
  function hideLens() {
    if (canvas.current) canvas.current.hidden = true;
  }
  function showLens(e: Stroke) {
    const source = preview ? el.current : still.current,
      glass = canvas.current;
    if (
      !editable ||
      !lens ||
      !source ||
      !glass ||
      !inFrame() ||
      e.pointerType === "touch"
    )
      return hideLens();
    const ctx = glass.getContext("2d");
    if (!ctx) return;
    const [x, y] = point(e);
    const r = e.currentTarget.getBoundingClientRect(),
      size = 114;
    const offsetX = e.clientX - r.left,
      offsetY = e.clientY - r.top;
    glass.style.left =
      (offsetX + size + 20 < r.width
        ? offsetX + 18
        : Math.max(0, offsetX - size - 18)) + "px";
    glass.style.top =
      clamp(offsetY - size / 2, 0, Math.max(0, r.height - size)) + "px";
    const span = (size * unit) / 3.5,
      res = glass.width;
    ctx.fillStyle = "#0c0e11";
    ctx.fillRect(0, 0, res, res);
    const sx =
      (source instanceof HTMLVideoElement
        ? source.videoWidth
        : source.naturalWidth) / v.width;
    const sy =
      (source instanceof HTMLVideoElement
        ? source.videoHeight
        : source.naturalHeight) / v.height;
    ctx.drawImage(
      source,
      (x - span / 2) * sx,
      (y - span / 2) * sy,
      span * sx,
      span * sy,
      0,
      0,
      res,
      res,
    );
    ctx.fillStyle = carColor(1);
    for (const offset of [res / 2 - 34, res / 2 + 8]) {
      ctx.fillRect(offset, res / 2 - 1.5, 26, 3);
      ctx.fillRect(res / 2 - 1.5, offset, 3, 26);
    }
    glass.hidden = false;
  }
  function down(e: Stroke) {
    if (!e.isPrimary || e.button !== 0 || !editable || !inFrame()) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const origin = point(e);
    setDrag({ origin, cursor: origin, frame, id: e.pointerId, mode });
    showLens(e);
  }
  function complete(e: Stroke) {
    if (!drag || e.pointerId !== drag.id) return;
    setDrag(null);
    if (!editable || !inFrame() || drag.frame !== frame || drag.mode !== mode)
      return;
    const end = point(e),
      bbox = boxBetween(drag.origin, end);
    if (
      mode === "select" &&
      onBox &&
      bbox[2] >= 4 &&
      bbox[3] >= 4 &&
      Math.max(bbox[2], bbox[3]) > 3 * unit
    )
      onBox(bbox);
    else click(end);
  }
  const error = (!preview && failed === frame) || (previewUrl && fallback);
  const indexLength = Math.max(3, String(v.frames - 1).length);
  const played = clip ? lapElapsed(clip, frame, v.fps) : frame / v.fps;
  const duration = clip?.lap_time ?? (bounded ? last / v.fps : v.duration);
  const toggleFullscreen = full || theater ? "Exit fullscreen" : "Fullscreen";
  return (
    <section
      className={"race-player" + (theater ? " rp-theater" : "")}
      ref={root}
      aria-label={review ? "Camera replay" : "Track recording"}
    >
      {review && focus && (
        <div className={"rp-heading" + (clip ? " rp-scoped" : "")}>
          <h3>Camera</h3>
          <div className="rp-heading-data">
            <span style={{ color: carColor(focus.id) }} title={focus.name}>{focus.name}</span>
            {!layers.speed && (
              <strong>
                {sample?.observed && sample.speed != null
                  ? sample.speed.toFixed(1)
                  : "—"}{" "}
                <small>km/h</small>
              </strong>
            )}
          </div>
          <div className="rp-camera-tools">
            {clip && onExitLap && (
              <button
                type="button"
                aria-label={
                  "Exit lap " + clip.lap_number + " and show full replay"
                }
                title={
                  "Lap " +
                  clip.lap_number +
                  (clip.estimated ? " · Estimated crossing" : "") +
                  " · Return to the full replay"
                }
                className="rp-exit-lap"
                onClick={() => {
                  setPlaying(false);
                  onExitLap();
                }}
              >
                Lap {clip.lap_number}
                {clip.estimated && <span className="rp-estimate">Est.</span>}
                <X size={14} />
              </button>
            )}
            <OverlayChooser
              layers={layers}
              change={changeLayers}
              calibrated={!!result?.calibration}
              multi={(result?.cars.length ?? 0) > 1}
              hasGate={gate?.length === 2}
              overhead={!!result?.bird}
              timed={timed}
            />
            <button
              type="button"
              aria-label="Follow car"
              title="Follow car"
              aria-pressed={zoom}
              onClick={() => setZoom(!zoom)}
            >
              {zoom ? <ZoomOut size={16} /> : <ZoomIn size={16} />}
              <span>Follow</span>
            </button>
          </div>
        </div>
      )}
      {cameras && (
        <div className="car-cameras" role="group" aria-label="Car cameras">
          {result.cars.map((car) => (
            <CarCamera
              key={car.id}
              car={car}
              color={carColor(car.id)}
              selected={car.id === focus?.id}
              onCar={onCar}
              video={v}
              frame={frame}
              playing={playing}
              source={preview ? el : loaded === frame && failed !== frame ? still : null}
              showSpeed={layers.speed && !!result.calibration}
              showClock={layers.clock && timed}
              showBest={layers.best}
              lap={car.id === focus?.id ? clip : undefined}
            />
          ))}
        </div>
      )}
      <div className="rp-screen">
        <div
          ref={viewport}
          className="rp-view"
          style={{
            width: "min(100%, " + (100 * v.width) / v.height + "cqh)",
            aspectRatio: v.width + "/" + v.height,
          }}
        >
          <div className="rp-scene" style={{ transform }}>
            {!fallback && (
              <video
                ref={el}
                src={previewUrl ?? base + "/preview"}
                preload="auto"
                playsInline
                muted
              loop={loop && !limited}
                onLoadedData={() => setReady(true)}
                onEnded={() => {
                  if (limited && loop && el.current && playing) {
                    el.current.currentTime = (playFrom + 0.2) / v.fps;
                    setFrame(playFrom);
                    el.current.play().catch(() => setPlaying(false));
                  } else {
                    setPlaying(false);
                    setFrame(playUntil);
                  }
                }}
                onError={() => {
                  setFallback(true);
                  setPlaying(false);
                }}
              />
            )}
            {!previewUrl && !preview && (
              <img
                ref={still}
                src={base + "/frames/" + frame}
                alt="Original video frame"
                draggable={false}
                onLoad={() => {
                  setFailed(-1);
                  setLoaded(frame);
                }}
                onError={() => {
                  setFailed(frame);
                  setPlaying(false);
                }}
              />
            )}
            <svg
              className="rp-overlay"
              viewBox={"0 0 " + v.width + " " + v.height}
              preserveAspectRatio="none"
              style={{
                cursor: editable
                  ? "crosshair"
                  : (review || playing) && canPlay
                    ? "pointer"
                    : "default",
                touchAction: editable ? "none" : "auto",
              }}
              onPointerDown={down}
              onPointerMove={(e) => {
                showLens(e);
                if (
                  drag &&
                  e.pointerId === drag.id &&
                  onBox &&
                  mode === "select"
                )
                  setDrag({ ...drag, cursor: point(e) });
              }}
              onPointerLeave={hideLens}
              onPointerCancel={() => {
                setDrag(null);
                hideLens();
              }}
              onPointerUp={complete}
              onClick={() => {
                if (review || playing) play();
              }}
            >
              {review && layers.gate && gate?.length === 2 && (
                <g aria-label="Finish line">
                  {[false, true].map((dash) => (
                    <line key={String(dash)}
                      x1={gate[0][0]} y1={gate[0][1]} x2={gate[1][0]} y2={gate[1][1]}
                      stroke={dash ? "white" : "#11151a"} strokeOpacity={0.85}
                      strokeWidth={2.5 * unit} strokeDasharray={dash ? 5 * unit : undefined}
                    />
                  ))}
                </g>
              )}
              {review && layers.path && (
                <>
                  <path
                    d={d}
                    stroke="#131a14"
                    opacity=".62"
                    strokeWidth={4.3 * unit}
                    fill="none"
                  />
                  <path
                    d={d}
                    stroke={carColor(focus?.id ?? 1)}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    strokeWidth={2.15 * unit}
                    fill="none"
                  />
                  {dots && (
                    <path
                      d={dots}
                      fill="none"
                      stroke="var(--amber)"
                      strokeWidth={5.5 * unit}
                      strokeLinecap="round"
                    />
                  )}
                </>
              )}
              {review && layers.trails && result && result.cars.length > 1 &&
                result.cars.map((car) => {
                  const from = Math.max(first, frame - Math.round(v.fps * 1.2));
                  const tail = car.samples.slice(from - result.start_frame, frame - result.start_frame + 1);
                  return <path key={car.id} className="rp-trail" d={traces(tail).d}
                    stroke={carColor(car.id)} strokeWidth={2.4 * unit}
                    fill="none" strokeLinejoin="round" strokeLinecap="round" />;
                })}
              {review &&
                layers.boxes &&
                result?.cars.map((car) => {
                  const row = car.samples[frame - result.start_frame];
                  if (!row || (row.state === "lost" && !row.recovery))
                    return null;
                  const hit = row.observed ? undefined : row.recovery,
                    highlighted = car.id === focus?.id;
                  const shade = carColor(car.id);
                  const label = cameras ? pad(car.id) : car.name;
                  const suffix = result.cars.length > 1 ? " · " + label : "";
                  return (
                    <Box
                      key={car.id}
                      unit={unit}
                      width={v.width}
                      box={hit?.bbox ?? row.bbox}
                      tag={tags?.get(car.id)}
                      dashed={!row.observed}
                      highlight={highlighted}
                      color={
                        row.observed ? shade : hit ? "var(--amber)" : "#ccd4df"
                      }
                      name={
                        row.observed
                          ? label
                          : hit
                            ? "RF " + (hit.score * 100).toFixed(0) + "%" + suffix
                            : "PRED" + suffix
                      }
                    />
                  );
                })}
              {mode === "select" && !playing && suggestions?.map((box, i) =>
                box && <Box key={i} unit={unit} width={v.width} box={box} dashed
                  color="var(--cyan)" name={"RF " + (i + 1)} />)}
              {mode === "select" &&
                frame === start &&
                cars.map((car) => (
                  <Box
                    key={car.id}
                    unit={unit}
                    width={v.width}
                    box={car.bbox}
                    name={car.name}
                    color={carColor(car.id)}
                    highlight={car.id === active}
                  />
                ))}
              {editable && draft && draft[2] > 0 && draft[3] > 0 && (
                <rect
                  x={draft[0]}
                  y={draft[1]}
                  width={draft[2]}
                  height={draft[3]}
                  fill="#c1fb5028"
                  stroke={carColor(1)}
                  strokeWidth={1.5 * unit}
                />
              )}
              {gridPreview && (
                <g className="rp-grid-preview" pointerEvents="none" fill="none">
                  {gridPreview.lines.map((line, i) => (
                    <polyline key={i} points={line.map(p => p.join(",")).join(" ")}
                      stroke="var(--cyan)" opacity=".85" strokeWidth={1.35 * unit} />
                  ))}
                  {gridPreview.points.map(([x, y], i) => gridPreview.rejected?.includes(i) ? null : (
                    <circle key={i} cx={x} cy={y} r={3 * unit}
                      fill="var(--accent)" stroke="#14201d" strokeWidth={unit} />
                  ))}
                </g>
              )}
              {!gridPreview && (mode === "scale" || mode === "finish") && (
                <>
                  <polygon
                    points={cal.points.map((p) => p.join(",")).join(" ")}
                    stroke={carColor(1)}
                    strokeWidth={unit * 2}
                    fill="#c1fb501c"
                  />
                  <polyline
                    points={cal.finish.map((p) => p.join(",")).join(" ")}
                    stroke="var(--amber)"
                    fill="none"
                    strokeWidth={unit * 3}
                  />
                  {[...cal.points, ...cal.finish].map(([x, y], i) => (
                    <g key={i}>
                      <circle
                        cx={x}
                        cy={y}
                        r={5 * unit}
                        fill={
                          i < cal.points.length ? carColor(1) : "var(--amber)"
                        }
                        stroke="#14201d"
                        strokeWidth={1.5 * unit}
                      />
                      <text
                        x={x + (x > v.width - 20 * unit ? -17 : 7) * unit}
                        y={y + (y < 23 * unit ? 19 : -9) * unit}
                        fontSize={14 * unit}
                        fontWeight="700"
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
          {editable && lens && (
            <canvas
              className="rp-lens"
              hidden
              width={228}
              height={228}
              ref={canvas}
            />
          )}
        </div>
        {error ? (
          <div role="alert" className="rp-message">
            {previewUrl
              ? "This browser cannot play H.264 video."
              : "Could not load this frame. Try a different one."}
          </div>
        ) : (
          !preview &&
          loaded !== frame && (
            <div className="rp-message">
              <LoaderCircle size={17} className="rp-spinner" />
              Loading frame…
            </div>
          )
        )}
        {(!review || layers.frame) && (
          <div className="rp-frame">
            <span>F{pad(frame, indexLength)}</span> / {pad(last, indexLength)}
          </div>
        )}
        {review && focus && result && (
          <CameraHud
            layers={layers}
            car={focus}
            samples={samples}
            sample={sample}
            frame={frame}
            fps={v.fps}
            calibrated={!!result.calibration}
            view={result.bird}
            lap={clip}
          />
        )}
      </div>
      <div className="rp-deck">
        <div className={"rp-timeline" + (range && (range.start > 0 || range.end < last) ? " ar-marked" : "")}>
          <div className="rp-rail">
            <div
              style={{
                width:
                  (100 * (clamp(frame, first, last) - first)) /
                    Math.max(1, last - first) +
                  "%",
              }}
            />
            {review && gapMarkers}
          </div>
          {range && v.frames > 1 && (
            <div className="ar-window" aria-hidden="true" style={{
              left: (range.start / (v.frames - 1)) * 100 + "%",
              right: (1 - range.end / (v.frames - 1)) * 100 + "%",
            }} />
          )}
          <input
            aria-label={
              review && result?.bird
                ? "Shared playback position"
                : "Playback position"
            }
            aria-valuetext={
              (clip
                ? "Lap " +
                  clip.lap_number +
                  (clip.estimated ? ", estimated crossing" : "") +
                  ", "
                : "") +
              "Frame " +
              frame +
              ", " +
              stamp(played)
            }
            type="range"
            min={first}
            max={last}
            value={frame}
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <div className="rp-transport">
          <div
            className="rp-time"
            title={
              clip
                ? "Lap time · Recording " + stamp(frame / v.fps)
                : bounded ? "Recording time · Analysis starts at " + stamp(first / v.fps) : "Recording time"
            }
          >
            <span>{stamp(played)}</span>
            <small>
              <span> / </span>
              {stamp(duration)}
            </small>
          </div>
          <div className="rp-steps">
            <button
              type="button"
              aria-label="Previous frame"
              title="Previous frame (←)"
              disabled={frame <= first}
              onClick={() => seek(frame - 1)}
            >
              <StepBack size={18} fill="currentColor" />
            </button>
            <button
              type="button"
              className="rp-play"
              aria-label={playing ? "Pause" : "Play"}
              title={playing ? "Pause (Space)" : "Play (Space)"}
              disabled={!canPlay}
              onClick={play}
            >
              {playing ? (
                <Pause size={17} fill="currentColor" />
              ) : canPlay ? (
                <Play size={17} fill="currentColor" />
              ) : (
                <LoaderCircle size={17} className={error ? "" : "rp-spinner"} />
              )}
            </button>
            <button
              type="button"
              aria-label="Next frame"
              title="Next frame (→)"
              disabled={frame >= last}
              onClick={() => seek(frame + 1)}
            >
              <StepForward size={18} fill="currentColor" />
            </button>
          </div>
          <div className="rp-tools">
            {!review && (
              <button
                type="button"
                className="rp-magnifier"
                aria-label="Magnifier"
                title="Magnify under pointer"
                aria-pressed={lens}
                onClick={() => setLens(!lens)}
              >
                <Search size={17} />
              </button>
            )}
            <button
              type="button"
              className="rp-loop"
              aria-label="Loop"
              title={clip ? "Loop lap " + clip.lap_number : limited ? "Loop analysis range" : "Loop replay"}
              aria-pressed={loop}
              onClick={() => setLoop(!loop)}
            >
              <Repeat size={17} />
            </button>
            <div className="rp-rate">
              <select
                title="Playback speed"
                aria-label="Playback speed"
                value={rate}
                onChange={(e) => setRate(+e.target.value)}
              >
                {[0.1, 0.25, 0.5, 1, 1.5, 2].map((r) => (
                  <option key={r} value={r}>
                    {r}×
                  </option>
                ))}
              </select>
              <ChevronDown size={13} />
            </div>
            <button
              type="button"
              aria-label={toggleFullscreen + " camera"}
              title={toggleFullscreen + " camera"}
              onClick={fullscreen}
            >
              {full || theater ? (
                <Minimize size={18} />
              ) : (
                <Maximize size={18} />
              )}
            </button>
          </div>
        </div>
        {range && <AnalysisRange range={range} frame={frame} frames={v.frames}
          fps={v.fps} disabled={disabled} previewing={!!interval}
          onPreview={!canPlay ? undefined : () => {
            if (interval) setPlaying(false);
            else {
              setFrame(range.start);
              setPreviewRange(true);
              setPlaying(true);
            }
          }} />}
      </div>
    </section>
  );
}
