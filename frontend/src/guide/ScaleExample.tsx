import { useState } from "react";
import { Check, Grid3X3, Map, RotateCcw, Video } from "lucide-react";
import { usePointDrag } from "../calibration/usePointDrag";
import { crossing, misplaced, onCrossing, stage } from "./tileScene";
import GuideTrack from "./GuideTrack";
import type { Point } from "../types";
import "./scale-example.css";

const views = [
  { name: "Camera", icon: Video },
  { name: "Auto grid", icon: Grid3X3 },
  { name: "Overhead", icon: Map },
] as const;

function Cue({ point, aligned }: { point: Point; aligned: boolean }) {
  const dx = point[0] - crossing[0],
    dy = point[1] - crossing[1];
  const length = Math.hypot(dx, dy);
  const color =
    aligned || onCrossing(point) ? "var(--positive)" : "var(--amber)";
  return (
    <g
      transform={`translate(${crossing})`}
      stroke={color}
      fill="none"
      strokeWidth="2.5"
    >
      <circle r="12" fill="#101923" />
      {aligned ? (
        <path d="M-6 0l4 4 8-9" />
      ) : (
        <>
          <path d="M-6 0H6M0-6V6" />
          {length > 34 && (
            <g transform={`rotate(${(Math.atan2(dy, dx) * 180) / Math.PI})`}>
              <path d={`M16 0H${length - 10}M23-5L16 0l7 5`} />
            </g>
          )}
        </>
      )}
    </g>
  );
}

export default function ScaleExample() {
  const [view, setView] = useState<(typeof views)[number]["name"]>("Auto grid");
  const [result, setResult] = useState<"ready" | "retry" | "aligned">("ready");
  const aligned = result === "aligned";
  const { bind, drag } = usePointDrag(stage, (_, point) =>
    setResult(onCrossing(point) ? "aligned" : "retry"),
  );
  const dot = drag?.point ?? misplaced;
  return (
    <div className="tile-lesson" role="group" aria-label="Calibration practice">
      <div className="tile-views">
        {views.map(({ name, icon: Icon }) => (
          <button
            type="button"
            key={name}
            aria-pressed={view === name}
            onClick={() => setView(name)}
          >
            <Icon size={14} />
            {name}
          </button>
        ))}
      </div>
      <div className="tile-stage">
        <svg viewBox={`0 0 ${stage.width} ${stage.height}`} aria-hidden="true">
          <GuideTrack view={view} />
          {view === "Auto grid" && <Cue point={dot} aligned={aligned} />}
        </svg>
        {view === "Auto grid" && !aligned && (
          <button
            type="button"
            className="tile-handle"
            aria-label="Align the practice point"
            title="Drag to the crossing or click to align"
            style={{
              left: (dot[0] / stage.width) * 100 + "%",
              top: (dot[1] / stage.height) * 100 + "%",
            }}
            {...bind(0, ...misplaced)}
            onClick={() => setResult("aligned")}
          />
        )}
      </div>
      <div className="tile-caption">
        <span role="status">
          {view === "Camera" ? (
            "Distant tiles look smaller in the video."
          ) : view === "Overhead" ? (
            "Each square now represents one 50 cm tile."
          ) : aligned ? (
            <>
              <Check size={15} /> Aligned. Try Overhead.
            </>
          ) : result === "retry" ? (
            "Try again or tap the blue ring to align."
          ) : (
            "Drag the blue ring to the amber cross."
          )}
        </span>
        {view === "Auto grid" && aligned && (
          <button type="button" onClick={() => setResult("ready")}>
            <RotateCcw size={13} />
            Reset
          </button>
        )}
      </div>
    </div>
  );
}
