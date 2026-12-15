import { Ruler, Map, Activity } from "lucide-react";
import type { Sample } from "../types";
const num = (n: number | null | undefined, d = 1) =>
  n == null ? "—" : n.toFixed(d);
export function SpeedChart({
  samples,
  frame,
  fps,
  onSeek,
}: {
  samples: Sample[];
  frame: number;
  fps: number;
  onSeek: (f: number) => void;
}) {
  const valid = samples.filter((s) => s.speed != null);
  if (
    samples.length < 2 ||
    (samples.some((s) => s.world !== null) && !valid.length)
  )
    return (
      <div className="empty-analysis">
        <Activity />
        <div>
          <strong>Not enough measured motion to calculate speed.</strong>
          <p>
            Select the car on an earlier frame and run tracking again. At least
            two consecutive observed positions are needed.
          </p>
        </div>
      </div>
    );

  if (!valid.length)
    return (
      <div className="empty-analysis">
        <Ruler />
        <div>
          <strong>Set the scale to see your pace.</strong>
          <p>
            Mark a known rectangle and save calibration. Unobserved frames
            remain gaps.
          </p>
        </div>
      </div>
    );
  const start = samples[0].frame,
    end = samples[samples.length - 1].frame,
    max = valid.reduce((m, s) => Math.max(m, s.speed!), 5) * 1.15;
  const x = (f: number) => 55 + ((f - start) / Math.max(1, end - start)) * 910,
    y = (v: number) => 180 - (v / max) * 140;
  let path = "",
    previous = false;
  for (const s of samples) {
    if (s.speed === null) {
      previous = false;
      continue;
    }
    path += `${previous ? "L" : "M"}${x(s.frame)},${y(s.speed)} `;
    previous = true;
  }
  return (
    <svg
      className="speed-chart"
      viewBox="0 0 1000 215"
      aria-label="Speed chart; click to seek video"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onSeek(
          Math.round(
            start +
              Math.min(
                1,
                Math.max(
                  0,
                  (((e.clientX - r.left) / r.width) * 1000 - 55) / 910,
                ),
              ) *
                (end - start),
          ),
        );
      }}
    >
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line
            x1={55}
            x2={965}
            y1={y(t * max)}
            y2={y(t * max)}
            stroke="#e5e9e4"
          />
          <text x={44} y={y(t * max) + 4} textAnchor="end">
            {num(t * max, 0)}
          </text>
        </g>
      ))}
      <text x={15} y={20}>
        km/h
      </text>
      <path d={path} fill="none" stroke="#427c50" strokeWidth={2.5} />
      {frame >= start && frame <= end && (
        <line
          x1={x(frame)}
          x2={x(frame)}
          y1={30}
          y2={180}
          stroke="#819383"
          strokeDasharray="4 4"
        />
      )}
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <text key={t} x={55 + t * 910} y={203} textAnchor="middle">
          {num((start + t * (end - start)) / fps, 1)} s
        </text>
      ))}
    </svg>
  );
}
export function TrackMap({ samples }: { samples: Sample[] }) {
  const pts = samples.filter((s) => s.world != null);
  if (!pts.length)
    return (
      <div className="empty-analysis">
        <Map />
        <p>Save calibration to project the trajectory onto the track plane.</p>
      </div>
    );
  const xs = pts.map((p) => p.world![0]),
    ys = pts.map((p) => p.world![1]),
    minX = xs.reduce((a, b) => Math.min(a, b), Infinity),
    minY = ys.reduce((a, b) => Math.min(a, b), Infinity),
    scale = Math.min(
      900 /
        Math.max(0.1, xs.reduce((a, b) => Math.max(a, b), -Infinity) - minX),
      230 /
        Math.max(0.1, ys.reduce((a, b) => Math.max(a, b), -Infinity) - minY),
    );
  let path = "",
    previous = false;
  for (const s of samples) {
    if (!s.world || !s.observed) {
      previous = false;
      continue;
    }
    path += `${previous ? "L" : "M"}${50 + (s.world[0] - minX) * scale},${20 + (s.world[1] - minY) * scale} `;
    previous = true;
  }
  return (
    <svg
      className="track-map"
      viewBox="0 0 1000 275"
      aria-label="Measured trajectory in calibrated coordinates"
    >
      <defs>
        <pattern id="grid" width="30" height="30" patternUnits="userSpaceOnUse">
          <path
            d="M 30 0 L 0 0 0 30"
            fill="none"
            stroke="#e3e8e2"
            strokeWidth=".7"
          />
        </pattern>
      </defs>
      <rect width="1000" height="275" fill="url(#grid)" />
      <path d={path} fill="none" stroke="#427c50" strokeWidth="3" />
      <text x="20" y="265" fill="#708070" fontSize="11">
        Observed trajectory · gaps indicate occlusion · grid is decorative
      </text>
    </svg>
  );
}
