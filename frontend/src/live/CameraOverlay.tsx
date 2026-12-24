import type { PointerEvent } from "react";
import { dragBox } from "../box";
import { useBoxDrag } from "../useBoxDrag";
import { useCaptureEscape } from "./useCaptureEscape";
import { Candidate } from "./LiveMetric";
import {
  colors,
  selectedBox,
  type CameraDraft,
  type Status,
  type Box,
  type Point,
} from "./cameraState";

type Props = {
  status: Status;
  busy: boolean;
  draft?: CameraDraft;
  setDraft: (draft: CameraDraft) => void;
  saveMarks: (marks: { area: Point[]; finish: Point[] }) => void;
  choose: (box: Box) => void;
  chooseCar: (token: string) => void;
};

const path = (points: Point[]) => points.map((p) => p.join(",")).join(" ");

function Outline({
  box: [x, y, w, h],
  color,
  guessed = false,
}: {
  box: Box;
  color?: string;
  guessed?: boolean;
}) {
  const style = color ? "liveCar" : "liveFound";
  return (
    <rect
      className={style + (guessed ? " guessed" : "")}
      stroke={color}
      x={x - 4}
      y={y - 4}
      width={w + 8}
      height={h + 8}
    />
  );
}

function TrackedCars({ status }: { status: Status }) {
  if (status.run_id) return null;
  return status.cars.map(({ id, position, name }, i) => {
    if (!position) return null;
    const [x, y] = position.bbox;
    const color = colors[i % colors.length];
    return (
      <g key={id}>
        <Outline
          box={position.bbox}
          color={color}
          guessed={!position.observed}
        />
        <text x={x} y={y - 10} fill={color} {...{ translate: "no" }}>
          {name}
        </text>
      </g>
    );
  });
}

export default function CameraOverlay({
  status,
  busy,
  draft,
  setDraft,
  saveMarks,
  choose,
  chooseCar,
}: Props) {
  const mode = draft?.mode;
  const points = draft && mode !== "cars" ? draft.points : [];
  const scope = mode === "cars" && !busy ? status.preview_id ?? status.capture_id : undefined;
  const { point: at, drag, begin, move, end, interrupted, cancel } = useBoxDrag(scope, status, "edge");
  useCaptureEscape(drag ? cancel : undefined);
  const choices = status.choices ?? [];

  function down(e: PointerEvent<SVGSVGElement>) {
    if (mode === "cars") return begin(e);
    if (!mode || busy || !e.isPrimary || e.button !== 0) return;
    const point = at(e);
    if (mode === "finish" && points.length)
      saveMarks({ area: status.area, finish: [points[0], point] });
    else setDraft({ mode, points: [...points, point] });
  }

  function up(e: PointerEvent<SVGSVGElement>) {
    const selection = end(e);
    if (!selection || draft?.mode !== "cars") return;
    const box = selectedBox(...selection, draft.found);
    if (box) choose(box);
  }

  const [x, y, width, height] = drag ? dragBox(...drag) : [];
  return (
    <svg
      viewBox={`0 0 ${status.width} ${status.height}`}
      className={mode ? "marking" : ""}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={interrupted}
      onLostPointerCapture={interrupted}
    >
      <polygon
        className="liveArea"
        points={path(mode === "area" ? points : status.area)}
      />
      {!mode &&
        choices.map((item, index) => (
          <Candidate
            key={item.token}
            item={item}
            index={index}
            choose={chooseCar}
          />
        ))}
      {mode !== "finish" && status.finish.length === 2 && (
        <polyline className="liveFinish" points={path(status.finish)} />
      )}
      {points.map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={5} className="livePoint" />
      ))}

      {draft?.mode === "cars" ? (
        <>
          {draft.found.map((box, i) => (
            <Outline key={i} box={box} />
          ))}
          {draft.picks.map(({ bbox }, i) => (
            <Outline key={i} box={bbox} color={colors[i % colors.length]} />
          ))}
          {drag && (
            <rect
              className="liveFound"
              x={x}
              y={y}
              width={width}
              height={height}
            />
          )}
        </>
      ) : (
        <TrackedCars status={status} />
      )}
    </svg>
  );
}
