import { useReplayDisplay, PathModes, SpeedUnits } from "./ReplayDisplay";
import { displaySpeed, accelerationText, displaySettings } from "./speedColors";
import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { ChevronDown, Layers, RotateCcw, X } from "lucide-react";
import type { BirdProjection, Lap, ResultCar, Sample } from "../types";
import GMeter from "./GMeter";
import { fastest, lapAt, lapElapsed } from "./records";
import { bySamples, cameraTrail, carColor, trailSeconds } from "./paths";
import { estimateGaps, atFrame, between, dashSize, estimatedPosition } from "./estimatedPath";
import "./camera-overlays.css";

const defaults = {
  path: true,
  boxes: true,
  cameras: true,
  trails: false,
  gate: true,
  frame: true,
  map: false,
  speed: true,
  acceleration: true,
  meter: true,
  clock: true,
  best: true,
};
type LayersState = typeof defaults;
type Layer = keyof LayersState;
const preferenceKey = "rc-track-studio.camera-layers.v1";
const keys = Object.keys(defaults) as Layer[];

const metricDefaults = {
  ...defaults, trails: true, frame: false, speed: false, acceleration: false,
  meter: false, clock: false, best: false,
};
function readPreferences(metric: boolean) {
  const layers = { ...(metric ? metricDefaults : defaults) };
  try {
    const saved = JSON.parse(localStorage.getItem(preferenceKey) ?? "{}");
    for (const key of keys)
      if (typeof saved?.[key] === "boolean") layers[key] = saved[key];
  } catch {
    // Offline replay can be opened in a restricted browser context.
  }
  return layers;
}
export function useCameraOverlays(metric = false) {
  const [layers, setLayers] = useState(() => readPreferences(metric));
  const change = useCallback((next: LayersState) => {
    setLayers(next);
    try {
      localStorage.setItem(preferenceKey, JSON.stringify(next));
    } catch {
      // Keep preferences for the in-memory session if storage is disabled.
    }
  }, []);
  return [layers, change] as const;
}

type ChooserProps = {
  layers: LayersState;
  change: (next: LayersState) => void;
  calibrated: boolean;
  multi: boolean;
  focusWindow?: boolean;
  hasGate: boolean;
  overhead: boolean;
  timed: boolean;
};
export const OverlayChooser = memo(function OverlayChooser({
  layers,
  change,
  calibrated,
  multi,
  focusWindow,
  hasGate,
  overhead,
  timed,
}: ChooserProps) {
  const { changeDisplay } = useReplayDisplay();
  const [open, setOpen] = useState(false);
  const picker = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const id = useId();
  const close = () => {
    setOpen(false);
    trigger.current?.focus({ preventScroll: true });
  };
  useEffect(() => {
    if (!open) return;
    const dismiss = (e: Event) => {
      if (!picker.current?.contains(e.target as Node)) setOpen(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        close();
      }
    };
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("focusin", dismiss);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);
  function toggle(key: Layer, label: string, enabled = true) {
    return (
      <label className="co-option" key={key}>
        {label}
        <input
          type="checkbox"
          role="switch"
          checked={enabled && layers[key]}
          disabled={!enabled}
          onChange={() => change({ ...layers, [key]: !layers[key] })}
        />
      </label>
    );
  }
  return (
    <div ref={picker} className="co-picker">
      <button
        ref={trigger}
        type="button"
        aria-label="Overlays"
        title="Choose replay overlays"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
        className="co-trigger"
      >
        <Layers size={16} />
        <span>Overlays</span>
        <ChevronDown size={13} />
      </button>
      {open && (
        <div
          className="co-menu"
          role="dialog"
          aria-label="Camera overlays"
          id={id}
        >
          <div className="co-title">
            Camera overlays
            <button type="button" aria-label="Close overlays" onClick={close}>
              <X size={16} />
            </button>
          </div>
          <div className="co-options">
            {overhead && (
              <fieldset>
                <legend>Overhead path</legend>
                <PathModes />
              </fieldset>
            )}
            {calibrated && (
              <fieldset>
                <legend>Speed unit</legend>
                <SpeedUnits />
              </fieldset>
            )}
            <fieldset>
              <legend>Tracking</legend>
              {toggle("path", "Car trail", !(multi && layers.trails))}
              {toggle("boxes", "Tracking boxes")}
              {(multi || focusWindow) && toggle("cameras", "Car focus")}
              {multi && toggle("trails", "All car trails")}
              {hasGate && toggle("gate", "Finish line")}
              {toggle("frame", "Frame number")}
              {toggle("map", "Mini map", overhead)}
            </fieldset>
            <fieldset>
              <legend>Telemetry</legend>
              {toggle("speed", "Speed", calibrated)}
              {toggle("acceleration", "Acceleration", calibrated)}
              {toggle("meter", "G meter", overhead)}
              {toggle("clock", "Lap clock", timed)}
              {toggle("best", "Fastest lap", timed)}
            </fieldset>
            {(!overhead || !timed) && (
              <small>
                {!overhead &&
                  "Calibrate the track for the full telemetry display. "}
                {!timed &&
                  "The lap overlays need a finish line and a complete lap."}
              </small>
            )}
          </div>
          <div className="co-actions">
            <button type="button" onClick={() => {
              change({ ...(focusWindow ? metricDefaults : defaults) });
              changeDisplay(displaySettings());
            }}>
              <RotateCcw size={13} /> Reset defaults
            </button>
            <button
              type="button"
              onClick={() => {
                const cleared = { ...defaults };
                for (const key of keys) cleared[key] = false;
                change(cleared);
              }}
            >
              Clear all
            </button>
          </div>
        </div>
      )}
    </div>
  );
});

type TrailProps = {
  car: ResultCar;
  frame: number;
  first: number;
  last: number;
  fps: number;
  unit: number;
};

export const CameraTrail = memo(function CameraTrail({
  car, frame, first, last, fps, unit,
}: TrailProps) {
  const parts = cameraTrail(car.samples, frame, first, fps);
  const gaps = useMemo(() => estimateGaps(car.samples, fps, car.stats.top_speed), [car, fps]);
  const span = Math.max(1, Math.round(fps * trailSeconds));
  const start = Math.max(first, frame - span);
  return (
    <g className="rp-trail" fill="none" strokeLinecap="round" strokeLinejoin="round">
      {between(gaps, start, frame).map(gap => {
        if (gap.start < first || gap.end > last) return null;
        const a = atFrame(gap, Math.max(start, gap.start));
        const b = atFrame(gap, Math.min(frame, gap.end));
        const dash = dashSize(gap, 2 * unit);
        return <path key={gap.start} d={"M" + a.join(" ") + "L" + b.join(" ")}
          stroke={carColor(car.id)} strokeLinecap="butt" strokeWidth={2.5 * unit}
          strokeOpacity={1 - Math.max(0, frame - gap.end) / span}
          strokeDasharray={dash + " " + dash}>
          <title>Estimated position</title>
        </path>;
      })}
      {/* Paint outlines first so their caps never cut across the colored line. */}
      <g stroke="#080e18" opacity={0.72}>
        {parts.map(({ d, opacity }) => d && (
          <path key={opacity} d={d} strokeOpacity={opacity}
            strokeWidth={(3.1 + 2 * opacity) * unit} />
        ))}
      </g>
      <g stroke={carColor(car.id)}>
        {parts.map(({ d, opacity }) => d && (
          <path key={opacity} d={d} strokeOpacity={opacity}
            strokeWidth={(1.3 + 2 * opacity) * unit} />
        ))}
      </g>
      {parts.map(({ dots, opacity }) => dots && (
        <path key={opacity} d={dots} stroke="var(--amber)"
          strokeOpacity={opacity} strokeWidth={5 * unit} />
      ))}
    </g>
  );
});

const miniMapPath = bySamples((samples) => {
  const coords: string[] = [];
  let previous = -2;
  for (const s of samples) {
    if (!s.observed || !s.bev) continue;
    const join = previous + 1 === s.frame && s.state !== "corrected";
    coords.push(
      (join ? "L" : "M") + Math.round(s.bev[0]) + " " + Math.round(s.bev[1]),
    );
    previous = s.frame;
  }
  return coords.join(" ");
});

function MiniMap({
  view,
  samples,
  sample,
  frame,
  fps,
  topSpeed,
}: {
  frame: number;
  fps: number;
  topSpeed: number | null;
  view: BirdProjection;
  samples: Sample[];
  sample?: Sample;
}) {
  const line = miniMapPath(samples);
  const gaps = useMemo(() => estimateGaps(samples, fps, topSpeed, view.ppm), [samples, fps, topSpeed, view.ppm]);
  const dot = sample?.observed ? sample.bev : estimatedPosition(gaps, frame);
  const r = Math.max(view.width, view.height) / 27;
  return (
    <svg
      className="co-map"
      viewBox={[-r, -r, view.width + 2 * r, view.height + 2 * r].join(" ")}
      role="img"
      aria-label={
        dot
          ? sample?.observed ? "Mini map with observed car position" : "Mini map with estimated position"
          : "Mini map without current position"
      }
    >
      <path
        d={line}
        fill="none"
        stroke="#a7b3bf"
        strokeWidth={r * 0.6}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {gaps.map(gap => (
        <path key={gap.start} d={"M" + gap.from.join(" ") + "L" + gap.to.join(" ")}
          fill="none" stroke="white" strokeWidth={r * 0.5} strokeDasharray={dashSize(gap, r * 0.5)} />
      ))}
      {view.finish.length === 2 && (
        <polyline
          points={view.finish.map((p) => p.join(",")).join(" ")}
          stroke="#fff"
          strokeWidth={r * 0.65}
        />
      )}
      {dot && (
        <circle
          cx={dot[0]}
          cy={dot[1]}
          r={r}
          fill={sample?.observed ? "var(--accent)" : "#0c0e11"}
          stroke={sample?.observed ? "#0c0e11" : "white"}
          strokeDasharray={sample?.observed ? undefined : r}
          strokeWidth={r * 0.45}
        />
      )}
    </svg>
  );
}

type HudProps = {
  car: ResultCar;
  samples: Sample[];
  sample?: Sample;
  frame: number;
  fps: number;
  calibrated: boolean;
  view?: BirdProjection;
  lap?: Lap;
  layers: LayersState;
};

export function CameraHud({
  car,
  samples,
  sample,
  frame,
  fps,
  calibrated,
  view,
  lap,
  layers,
}: HudProps) {
  const best = useMemo(() => fastest(car), [car]);
  const current = lapAt(car, frame, lap);
  const { unit } = useReplayDisplay();
  const speed = displaySpeed(sample?.observed ? sample.speed : null, unit);
  const accel = sample?.observed ? sample.accel : null;
  const timingNote = (l: Lap) =>
    l.estimated ? (
      <span className="co-gap" aria-label="Estimated gate crossing">
        Est.
      </span>
    ) : (
      l.has_gaps && (
        <span className="co-gap" aria-label="Tracking gap">
          gap
        </span>
      )
    );
  return (
    <>
      {best && (layers.clock || layers.best) && (
        <div className="co-timing">
          {layers.clock && (
            <div>
              <span>
                {current ? "Lap " + current.lap_number : "Lap"}{" "}
                {current && timingNote(current)}
              </span>
              <b>
                {current
                  ? lapElapsed(current, frame, fps).toFixed(3) + " s"
                  : "—"}
              </b>
            </div>
          )}
          {layers.best && (
            <div className="co-best">
              <span>
                Best L{best.lap_number} {timingNote(best)}
              </span>
              <b>{best.lap_time.toFixed(3)} s</b>
            </div>
          )}
        </div>
      )}
      {layers.meter && view && (
        <GMeter inset samples={samples} frame={frame} fps={fps} />
      )}
      {layers.map && view && (
          <MiniMap view={view} samples={samples} sample={sample} frame={frame} fps={fps} topSpeed={car.stats.top_speed} />
      )}
      {calibrated && (layers.speed || layers.acceleration) && (
        <div className="co-readings">
          {layers.speed && (
            <div className="co-speed">
              <b>{speed != null ? speed.toFixed(1) : "—"}</b>
              <small>{unit}</small>
            </div>
          )}
          {layers.acceleration && (
            <div data-phase={sample?.phase}>
              <b>{accelerationText(accel)}</b>
              <small>m/s²</small>
            </div>
          )}
        </div>
      )}
    </>
  );
}
