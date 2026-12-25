import { dragBox } from "../box";
import { useBoxDrag } from "../useBoxDrag";
import type { Mode } from "../flow/navigation";
import {clamp} from "./clamp";
import type { RecordingPlayback } from "./useRecordingPlayback";
import { usePlaybackClock } from "./usePlaybackClock";
import { useReplayScreen, useViewWidth } from "./useReplayScreen";
import TrackingBox from "./TrackingBox";
import { useEffect, useEffectEvent, useRef, useState } from "react";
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
} from "lucide-react";
import type {
  Car,
  Cal,
  Point,
  ResultCar,
  Video,
} from "../types";
import { carColor, sampleAtFrame } from "./paths";
import GridOverlay from "../calibration/GridOverlay";
import type { GridEdits } from "../calibration/useGridEdits";
import "./race-player.css";
import AnalysisRange, { stamp, type RangeEditor } from "../analysis/AnalysisRange";

type Props = {
  playback: RecordingPlayback;
  video: Video;
  mode: Mode;
  /** Saved tracks, drawn in the Cars step away from the selection frame. */
  tracked?: ResultCar[];
  cars: Car[];
  finding?: boolean;
  suggestions?: (Pick<Car, "bbox"> | null)[];
  range?: RangeEditor;
  cal: Cal;
  gridPreview?: GridEdits;
  click: (p: Point) => void;
  cancelDrawing?: () => void;
  onBox?: (bbox: Car["bbox"]) => void;
  active: number;
  disabled: boolean;
};
const pad = (n: number, size = 2) => String(n).padStart(size, "0");
type Stroke = ReactPointer<SVGSVGElement>;
export default function RacePlayer({
  playback,
  video: v,
  mode,
  tracked,
  cars,
  finding = false,
  suggestions,
  range,
  cal,
  gridPreview,
  click,
  onBox,
  cancelDrawing,
  active,
  disabled,
}: Props) {
  const { frame, setFrame, playing, setPlaying, rate, setRate, seek } = playback;
  const { root, theater, expanded, toggle } = useReplayScreen();
  const [viewport, displayWidth] = useViewWidth({ initial: 900, ignoreZero: true });
  const still = useRef<HTMLImageElement>(null),
    canvas = useRef<HTMLCanvasElement>(null);
  const [image, setImage] = useState<{ frame: number; status: "ready" | "failed" }>();
  const [loop, setLoop] = useState(false);
  const [lens, setLens] = useState(false);
  const [previewRange, setPreviewRange] = useState(false);
  const interval = previewRange && playing ? range : undefined;
  useEffect(() => {
    if (!playing || !range) setPreviewRange(false);
  }, [playing, !!range]);
  const base = "/api/videos/" + v.id;
  const last = v.frames - 1;
  // Limit playback only. The full timeline stays available for trimming.
  const playFrom = interval?.start ?? 0;
  const playUntil = interval?.end ?? last;
  const limited = !!interval;
  const unit = v.width / displayWidth;
  const stillState = image?.frame === frame ? image.status : "loading";
  const { el, video, ready: preview, failed: fallback, loaded } = usePlaybackClock({
    src: base + "/preview",
    stillReady: stillState === "ready",
    rate, frame, playing, fps: v.fps, playFrom, playUntil, limited, loop, setFrame, setPlaying,
  });
  const canPlay = preview || (fallback && stillState !== "failed");
  const editable = !disabled && !playing;
  const scope = editable ? [v.id, mode, frame].join("/") : undefined;
  const { point, drag, begin, move, end, cancel, interrupted } = useBoxDrag(scope, v, "pixel");
  const draft = drag && mode === "select" && onBox ? dragBox(...drag) : null;
  const inFrame = () =>
    preview
      ? !!el.current &&
        !el.current.seeking &&
        Math.floor(el.current.currentTime * v.fps) === frame
      : stillState === "ready";
  const play = () => {
    if (!canPlay) return;
    if (!playing && frame >= last) {
      setFrame(0);
      if (el.current) el.current.currentTime = 0;
    }
    setPlaying(!playing);
  };
  const shortcut = useEffectEvent((e: KeyboardEvent) => {
    if (e.defaultPrevented || document.querySelector("dialog[open],[aria-modal=true]")) return;
    if (e.key === "Escape") {
      if (drag) {
        cancel();
        hideLens();
      }
      if (cancelDrawing) cancelDrawing();
      else if (!drag && theater) void toggle();
      return;
    }
    const target = e.target instanceof Element ? e.target : null;
    if (
      finding ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.shiftKey ||
      drag ||
      target?.closest(
        "input:not([type=range]),select,textarea,a,[contenteditable=true],[role=dialog]",
      )
    )
      return;
    if (range && !disabled && !e.repeat) {
      const key = e.key.toLowerCase();
      if (key === "i") range.change(frame, range.end, frame);
      if (key === "o") range.change(range.start, frame, frame);
    }
    if (target?.closest("input[type=range]")) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(frame + (e.key === "ArrowRight" ? 1 : -1));
    }
    if (
      e.code === "Space" &&
      canPlay &&
      !target?.closest("button")
    ) {
      e.preventDefault();
      if (!e.repeat) play();
    }
  });
  function interrupt(e: Stroke) {
    if (interrupted(e)) hideLens();
  }
  function hideLens() {
    if (canvas.current) canvas.current.hidden = true;
  }
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    window.addEventListener("keydown", shortcut, { signal });
    window.addEventListener("blur", hideLens, { signal });
    return () => controller.abort();
  }, []);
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
    ctx.fillStyle = "#0e131b";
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
    ctx.fillStyle = "#edf6ff";
    for (const offset of [res / 2 - 34, res / 2 + 8]) {
      ctx.fillRect(offset, res / 2 - 1.5, 26, 3);
      ctx.fillRect(res / 2 - 1.5, offset, 3, 26);
    }
    glass.hidden = false;
  }
  function complete(e: Stroke) {
    const selection = end(e);
    if (!selection || !editable || !inFrame()) return;
    const bbox = dragBox(...selection).map(Math.round) as Car["bbox"];
    if (
      mode === "select" &&
      onBox &&
      bbox[2] >= 4 &&
      bbox[3] >= 4 &&
      Math.max(bbox[2], bbox[3]) > 3 * unit
    )
      onBox(bbox);
    else click(selection[1]);
  }
  const error = !preview && stillState === "failed";
  const indexLength = Math.max(3, String(last).length);
  const screenLabel = expanded ? "Exit fullscreen camera" : "Fullscreen camera";
  return (
    <section
      className={"race-player" + (theater ? " rp-theater" : "")}
      ref={root}
      aria-label="Track recording"
    >
      <div className="rp-screen">
        <div
          ref={viewport}
          className="rp-view"
          style={{
            width: "min(100%, " + (100 * v.width) / v.height + "cqh)",
            aspectRatio: v.width + "/" + v.height,
          }}
        >
          <div className="rp-scene">
            {!fallback && (
              <video
                {...video}
                preload="auto"
                onLoadedData={() => {
                  loaded();
                  setImage(undefined);
                }}
              />
            )}
            {!preview && (
              <img
                ref={still}
                src={base + "/frames/" + frame}
                alt="Original video frame"
                draggable={false}
                onLoad={() => setImage({ frame, status: "ready" })}
                onError={() => {
                  setImage({ frame, status: "failed" });
                  setPlaying(false);
                }}
              />
            )}
            <svg
              className="rp-overlay"
              viewBox={"0 0 " + v.width + " " + v.height}
              preserveAspectRatio="none"
              style={{
                cursor: editable ? "crosshair" : playing && canPlay ? "pointer" : "default",
                touchAction: editable ? "none" : "auto",
              }}
              onPointerDown={(e) => {
                if (editable && inFrame()) begin(e);
                showLens(e);
              }}
              onPointerMove={(e) => {
                showLens(e);
                if (onBox && mode === "select") move(e);
              }}
              onPointerLeave={hideLens}
              onPointerCancel={interrupt}
              onLostPointerCapture={interrupt}
              onPointerUp={complete}
              onClick={() => {
                if (playing) play();
              }}
            >
              {mode === "select" && frame !== range?.start && tracked?.map((car) => {
                const row = sampleAtFrame(car.samples, frame);
                if (!row || (row.state === "lost" && !row.recovery)) return null;
                const hit = row.observed ? undefined : row.recovery;
                return (
                  <TrackingBox
                    key={car.id}
                    unit={unit}
                    width={v.width}
                    box={hit?.bbox ?? row.bbox}
                    dashed={!row.observed}
                    color={row.observed ? carColor(car.id) : hit ? "var(--amber)" : "#ccd4df"}
                    name={
                      row.observed
                        ? car.name
                        : hit
                          ? "RF " + (hit.score * 100).toFixed(0) + "%"
                          : "PRED"
                    }
                  />
                );
              })}
              {mode === "select" && !playing && suggestions?.map((suggestion, i) =>
                suggestion && <TrackingBox key={i} unit={unit} width={v.width} box={suggestion.bbox} dashed
                  color="var(--cyan)" name={"#" + (i + 1)} />)}
              {mode === "select" &&
                frame === range?.start &&
                cars.map((car) => (
                  <TrackingBox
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
                  fill="var(--accent-tint)"
                  stroke="var(--grid-mark)"
                  strokeWidth={1.5 * unit}
                />
              )}
              {gridPreview && <GridOverlay edits={gridPreview} video={v} unit={unit} />}
              {!gridPreview && (mode === "scale" || mode === "finish") && (
                <>
                  <polygon
                    points={cal.points.map((p) => p.join(",")).join(" ")}
                    stroke="var(--grid-mark)"
                    strokeWidth={unit * 2}
                    fill="var(--accent-soft)"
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
                          i < cal.points.length ? "var(--grid-mark)" : "var(--amber)"
                        }
                        stroke="#101822"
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
            Could not load this frame. Try a different one.
          </div>
        ) : (
          !preview &&
          stillState === "loading" && (
            <div className="rp-message">
              <LoaderCircle size={17} className="rp-spinner" />
              Loading frame…
            </div>
          )
        )}
        {!preview && !fallback && stillState === "ready" && (
          <div role="status" className="rp-preparing">
            <LoaderCircle size={14} className="rp-spinner" />
            Preparing video…
          </div>
        )}
        <div className="rp-frame">
          <span>F{pad(frame, indexLength)}</span> / {pad(last, indexLength)}
        </div>
      </div>
      <div className="rp-deck" inert={finding}>
        <div className={"rp-timeline" + (range && (range.start > 0 || range.end < last) ? " ar-marked" : "")}>
          <div className="rp-rail">
            <div
              style={{
                width: (100 * frame) / Math.max(1, last) + "%",
              }}
            />
          </div>
          {range && v.frames > 1 && (
            <div className="ar-window" aria-hidden="true" style={{
              left: (range.start / (v.frames - 1)) * 100 + "%",
              right: (1 - range.end / (v.frames - 1)) * 100 + "%",
            }} />
          )}
          <input
            aria-label="Playback position"
            aria-valuetext={"Frame " + frame + ", " + stamp(frame / v.fps)}
            type="range"
            min={0}
            max={last}
            value={frame}
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <div className="rp-transport">
          <div className="rp-time" title="Recording time">
            <span>{stamp(frame / v.fps)}</span>
            <small>
              <span> / </span>
              {stamp(v.duration)}
            </small>
          </div>
          <div className="rp-steps">
            <button
              type="button"
              aria-label="Previous frame"
              title="Previous frame (←)"
              disabled={frame <= 0}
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
            <button
              type="button"
              className="rp-loop"
              aria-label="Loop"
              title={limited ? "Loop analysis range" : "Loop replay"}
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
              aria-label={screenLabel}
              title={screenLabel}
              onClick={toggle}
            >
              {expanded ? <Minimize size={18} /> : <Maximize size={18} />}
            </button>
          </div>
        </div>
        {range && <AnalysisRange range={range} frame={frame} video={v}
          disabled={disabled} previewing={!!interval}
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
