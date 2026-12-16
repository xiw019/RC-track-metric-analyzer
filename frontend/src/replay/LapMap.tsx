import { memo, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Route } from "lucide-react";
import type { Point, Video } from "../types";
import {
  type Aligned,
  type Course,
  coords,
  closestIndex,
  mapProjection,
  finitePoint,
  worldLine,
} from "./lapComparison";
import { estimateGaps } from "./estimatedPath";
import { frameRange, traces } from "./paths";
import { Delta } from "./LapPlot";

type Props = {
  a: Aligned;
  b: Aligned;
  course: Course;
  index: number;
  sector: number;
  gaps: number[];
  onSeek: (time: number) => void;
  media: HTMLVideoElement | HTMLImageElement | null;
  video: Video;
  frame: number;
  playing: boolean;
  inLap: boolean;
};
type Projection = ReturnType<typeof mapProjection>;

function Camera({
  a,
  media,
  video,
  frame,
  playing,
}: Pick<Props, "a" | "media" | "video" | "frame" | "playing">) {
  const ref = useRef<HTMLCanvasElement>(null);
  const row = a.byFrame.get(frame);
  const trail = traces(frameRange(a.rows, frame - Math.round(video.fps * 0.5), frame));
  // Reuse the main decoder. Repaint once a paused seek or fallback image finishes.
  useLayoutEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const draw = () => {
      const { width, height } = ctx.canvas;
      ctx.clearRect(0, 0, width, height);
      if (!media) return;
      if (media instanceof HTMLVideoElement) {
        if (
          media.seeking ||
          media.readyState < 2 ||
          (!playing && Math.abs(media.currentTime * video.fps - frame) > 1)
        )
          return;
      } else if (!media.complete || !media.naturalWidth) return;
      ctx.drawImage(media, 0, 0, width, height);
    };
    draw();
    media?.addEventListener("seeked", draw);
    media?.addEventListener("load", draw);
    return () => {
      media?.removeEventListener("seeked", draw);
      media?.removeEventListener("load", draw);
    };
  }, [media, frame, playing, video]);
  const height = Math.round((896 * video.height) / video.width);
  return (
    <div className="la-video" style={{ aspectRatio: video.width / video.height }}>
      <canvas ref={ref} width={896} height={height} />
      <svg viewBox={`0 0 ${video.width} ${video.height}`}>
        <path d={trail.d} stroke="var(--la-a)" strokeWidth={video.width / 340} fill="none" />
        {row?.observed && (
          <circle
            cx={row.x}
            cy={row.y}
            r={Math.max(row.bbox[2] * 0.68, video.width / 54)}
            stroke="var(--la-a)"
            strokeWidth={video.width / 320}
            fill="none"
          />
        )}
      </svg>
    </div>
  );
}

function coordinates(run: Aligned, project: Projection) {
  return run.samples.map((s) => (s?.observed && finitePoint(s.world) ? project(s.world) : undefined));
}
function lineFor(run: Aligned, project: Projection, fps: number) {
  const rows = run.byFrame;
  const estimates = estimateGaps(run.rows, fps, run.car.stats.top_speed).map((g) => {
    const from = rows.get(g.start)?.world,
      to = rows.get(g.end)?.world;
    return finitePoint(from) && finitePoint(to)
      ? "M" + coords(project(from)) + "L" + coords(project(to))
      : "";
  });
  return (
    <>
      <path d={worldLine(run.rows, project)} strokeWidth="3.2" stroke="currentColor" />
      {estimates.length > 0 && (
        <path d={estimates.join("")} stroke="#e1edff" strokeWidth="2.5" strokeDasharray="2 4" />
      )}
    </>
  );
}

const Track = memo(function Track({
  course,
  project,
  a,
  b,
  gaps,
  points,
  delta,
  fps,
}: Pick<Props, "a" | "b" | "course" | "gaps"> & {
  project: Projection;
  points: (Point | undefined)[];
  delta: boolean;
  fps: number;
}) {
  const road = course.path.map(project);
  const d = "M" + road.map(coords).join("L") + "Z";
  const [x, y] = road[0],
    direction = Math.atan2(road[1][1] - y, road[1][0] - x);
  // Place turn labels in free space, including for rotated and mirrored tracks.
  const reserved: Point[] = [[x, y]];
  const turns = course.corners
    ?.filter((c) => finitePoint(c.world))
    .map((c) => {
      const [cx, cy] = project(c.world);
      let label: Point = [cx, cy],
        best = -Infinity;
      for (let j = 0; j < 16; j++) {
        const angle = (Math.PI * j) / 8,
          u = cx + 40 * Math.cos(angle),
          v = cy + 40 * Math.sin(angle);
        const score = Math.min(
          u,
          600 - u,
          v,
          412 - v,
          ...road.map(([x, y]) => Math.hypot(u - x, v - y)),
          ...reserved.map(([x, y]) => Math.hypot(u - x, v - y) - 10),
        );
        if (score > best) {
          label = [u, v];
          best = score;
        }
      }
      reserved.push(label);
      return best > 18 ? (
        <text key={c.name} x={label[0]} y={label[1] + 5}>
          {c.name}
        </text>
      ) : null;
    });
  return (
    <>
      <g fill="none" strokeLinejoin="round" strokeLinecap="round">
        <path d={d} stroke="#435166" strokeWidth="29" />
        <path d={d} stroke="#223143" strokeWidth="27" />
        {delta ? (
          points.map((p, i) => {
            const prev = points[i - 1];
            if (
              !p ||
              !prev ||
              !b.samples[i]?.observed ||
              !b.samples[i - 1]?.observed ||
              a.samples[i]?.state === "corrected"
            )
              return null;
            const diff = gaps[Math.min(i + 2, gaps.length - 1)] - gaps[Math.max(0, i - 2)];
            return (
              <path
                key={i}
                d={"M" + coords(prev) + "L" + coords(p)}
                strokeWidth="5"
                stroke={diff <= 0 ? "var(--la-a)" : "var(--la-loss)"}
              />
            );
          })
        ) : (
          <>
            <g color="var(--la-b)">{lineFor(b, project, fps)}</g>
            <g color="var(--la-a)">{lineFor(a, project, fps)}</g>
          </>
        )}
      </g>
      <g transform={`translate(${x},${y}) rotate(${(direction * 180) / Math.PI})`}>
        <path d="M0 -19V19" stroke="#edf4ff" strokeDasharray="3 3" strokeWidth="4">
          <title>Finish</title>
        </path>
      </g>
      {turns}
    </>
  );
});

export default function LapMap(props: Props) {
  const { course, a, b, frame, gaps, index, sector, video, onSeek, inLap } = props;
  const [mode, setMode] = useState("Lines");
  const project = useMemo(() => mapProjection(course.path, [a.rows, b.rows]), [course, a, b]);
  const pa = useMemo(() => coordinates(a, project), [a, project]);
  const pb = useMemo(() => coordinates(b, project), [b, project]);
  const dot = pa[index],
    other = pb[index],
    delta = mode === "Delta",
    camera = mode === "Video";
  const distance = (index / (gaps.length - 1)) * course.length;
  const turn = course.corners?.reduce(
    (p, c) => (Math.abs(c.distance - distance) < Math.abs((p?.distance ?? Infinity) - distance) ? c : p),
    undefined as NonNullable<Course["corners"]>[number] | undefined,
  );
  return (
    <section className="la-card">
      <div className="la-head">
        <h2>
          <Route size={17} />
          Racing line
        </h2>
        <div className="la-tabs">
          {["Lines", "Delta", "Video"].map((v) => (
            <button
              key={v}
              type="button"
              aria-pressed={v === mode}
              onClick={() => {
                setMode(v);
                if (v === "Video" && !inLap) onSeek(0);
              }}
            >
              {v}
            </button>
          ))}
        </div>
      </div>
      <div className="la-mapwrap">
        {camera ? (
          <div className="la-film">
            {inLap ? (
              <Camera {...props} frame={frame} />
            ) : (
              <button type="button" onClick={() => onSeek(0)}>
                Go to lap {a.lap.lap_number}
              </button>
            )}
          </div>
        ) : (
          <svg
            className="la-map"
            viewBox="0 0 600 412"
            role="img"
            aria-label={delta ? "Time gained and lost on track" : "Lap trajectories"}
            onClick={(event) => {
              const m = event.currentTarget.getScreenCTM();
              if (!m) return;
              const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(m.inverse());
              const idx = closestIndex(pa, [p.x, p.y]) ?? closestIndex(pb, [p.x, p.y]);
              if (idx != null) onSeek(a.times[idx]);
            }}
          >
            <Track {...{ a, b, course, gaps, project, delta, points: pa, fps: video.fps }} />
            {other && !delta && (
              <circle
                cx={other[0]}
                cy={other[1]}
                r={6}
                stroke="#101824"
                strokeWidth={2}
                fill="var(--la-b)"
              />
            )}
            {dot && (
              <g transform={"translate(" + coords(dot) + ")"}>
                <circle r={16} fill="#54e6ba33" />
                <circle
                  r={7.3}
                  fill={delta ? "white" : "var(--la-a)"}
                  stroke="#121b28"
                  strokeWidth={2.4}
                />
              </g>
            )}
          </svg>
        )}
        <div className="la-key">
          <b className="la-a">{delta ? "Time gained" : `Lap ${a.lap.lap_number} · ${a.car.name}`}</b>
          {!camera && (
            <b className={delta ? "la-lost" : "la-b"}>
              {delta ? "Time lost" : `Lap ${b.lap.lap_number} · ${b.car.name}`}
            </b>
          )}
        </div>
      </div>
      <div className="la-location">
        <b>S{sector + 1}</b>
        <span>
          {turn ? `Near ${turn.name} · ` : ""}
          {distance.toFixed(1)} m
        </span>
        <strong>
          <Delta value={gaps[index]} /> <small>s</small>
        </strong>
      </div>
    </section>
  );
}
