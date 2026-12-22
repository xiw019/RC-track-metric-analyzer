import { useState, type PointerEvent } from "react";
import { Flag } from "lucide-react";
import { tr } from "../locale/Language";

type Point = [number, number];
export type Track =
  | {
      state: "missing" | "scanning" | "lost";
    }
  | {
      state: "ready";
      reviewed?: boolean;
      id: string;
      width: number;
      height: number;
      ppm: number;
      finish: Point[];
      trails?: Record<string, Point[]>;
      positions: Record<string, Point>;
    };
export type Choice = {
  token: string;
  bbox: [number, number, number, number];
};

type Action = { choose: (token: string) => void };

export function Candidate({
  item,
  index,
  choose,
}: Action & { item: Choice; index: number }) {
  const [x, y, w, h] = item.bbox;
  return (
    <g
      className="liveChoice"
      onPointerDown={(e) => {
        if (e.button === 0) choose(item.token);
      }}
    >
      <rect x={x - 12} y={y - 12} width={w + 24} height={h + 24} rx={7} />
      <text x={x - 8} y={y < 38 ? y + h + 34 : y - 17}>
        {index + 1}
      </text>
    </g>
  );
}

export default function LiveMetric({
  track,
  choices,
  cars,
  choose,
  setFinish,
  busy,
}: Action & {
  track: Extract<Track, { state: "ready" }>;
  choices: Choice[];
  cars: { id: number; color: string }[];
  setFinish?: (line: Point[]) => void;
  busy: boolean;
}) {
  const { width, height, ppm, finish, positions } = track;
  const [editing, edit] = useState(false);
  const [start, anchor] = useState<Point>();
  const [cursor, hover] = useState<Point>();
  const picking = !!setFinish && (editing || !finish.length);

  function reset() {
    anchor(undefined);
    hover(undefined);
    edit(false);
  }

  function position(e: PointerEvent<SVGSVGElement>): Point | undefined {
    const matrix = e.currentTarget.getScreenCTM();
    if (!matrix) return;
    const { x, y } = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      matrix.inverse(),
    );
    if (x >= 0 && x < width && y >= 0 && y < height) return [x, y];
  }

  function mark(e: PointerEvent<SVGSVGElement>) {
    if (!picking || busy || !e.isPrimary || e.button !== 0) return;
    const point = position(e);
    if (!point) return;
    if (!start) {
      edit(true);
      anchor(point);
    } else {
      setFinish?.([start, point]);
      reset();
    }
  }

  return (
    <section className="liveMetric">
      <header>
        <b>Live Track Metric</b>
        <small>0.5 m grid</small>
        {setFinish && (
          <button
            className={!finish.length && !editing ? "cta" : ""}
            disabled={busy}
            aria-pressed={editing}
            onClick={() => (editing ? reset() : edit(true))}
          >
            <Flag size={16} /> {editing ? "Cancel" : "Finish line"}
          </button>
        )}
      </header>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        aria-label={tr("Track map")}
        className={picking ? "marking" : ""}
        onPointerDown={mark}
        onPointerMove={start ? (e) => hover(position(e)) : undefined}
        onPointerLeave={() => hover(undefined)}
      >
        <image
          width={width}
          height={height}
          href={`/api/live/track/${track.id}`}
        />
        <defs>
          <pattern
            id="liveTiles"
            patternUnits="userSpaceOnUse"
            width={ppm / 2}
            height={ppm / 2}
          >
            <path
              d={`M 0 ${ppm / 2} V0 H${ppm / 2}`}
              stroke="#ffffff55"
              fill="none"
            />
          </pattern>
        </defs>
        <rect width={width} height={height} fill="url(#liveTiles)" />
        {picking && start && (
          <g pointerEvents="none">
            {cursor && (
              <line
                x1={start[0]}
                y1={start[1]}
                x2={cursor[0]}
                y2={cursor[1]}
                className="liveFinish"
                strokeDasharray="6 4"
              />
            )}
            <circle className="livePoint" cx={start[0]} cy={start[1]} r={6} />
          </g>
        )}
        {!picking && finish.length === 2 && (
          <line
            x1={finish[0][0]}
            y1={finish[0][1]}
            x2={finish[1][0]}
            y2={finish[1][1]}
            className="liveFinish"
          />
        )}
        {choices.map(({ token }, i) => {
          const p = positions[token];
          return (
            p && (
              <g
                key={token}
                className="liveChoice"
                transform={`translate(${p})`}
                onPointerDown={(e) => {
                  if (e.button === 0) choose(token);
                }}
              >
                <circle r={21} />
                <text textAnchor="middle" y={7}>
                  {i + 1}
                </text>
              </g>
            )
          );
        })}
        {cars.map(
          ({ id, color }) =>
            track.trails?.[id] && (
              <polyline
                key={id}
                fill="none"
                stroke={color}
                strokeWidth={4}
                points={track.trails[id].join(" ")}
                pointerEvents="none"
              />
            ),
        )}
        {cars.map(({ id, color }) => {
          const p = positions[id];
          return (
            p && (
              <g key={id} transform={`translate(${p})`} pointerEvents="none">
                <circle r={16} fill={color} stroke="black" strokeWidth={2} />
                <text
                  textAnchor="middle"
                  y={6}
                  fill="black"
                  fontSize={17}
                  fontWeight={700}
                >
                  {id}
                </text>
              </g>
            )
          );
        })}
      </svg>
      <small role="status">
        {picking
          ? start
            ? "Click the opposite edge of the same lane."
            : "Click both ends of the finish line on this overhead map."
          : "Reference image with live positions"}
      </small>
    </section>
  );
}
