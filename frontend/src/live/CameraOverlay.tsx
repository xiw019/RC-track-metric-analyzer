import { useState, type PointerEvent } from "react";
import { Candidate } from "./LiveMetric";
import {
  colors,
  dragBox,
  selectedBox,
  type Status,
  type Box,
  type CarPick,
  type Point,
  type Mode,
} from "./cameraState";

type Props = {
  status: Status;
  busy: boolean;
  mode?: Mode;
  points: Point[];
  found: Box[];
  picks: CarPick[];
  setPoints: (points: Point[]) => void;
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
  mode,
  points,
  found,
  picks,
  setPoints,
  saveMarks,
  choose,
  chooseCar,
}: Props) {
  const [drag, setDrag] = useState<[Point, Point]>();
  const choices = status.choices ?? [];
  function at(e: PointerEvent<SVGSVGElement>): Point {
    const box = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number, high: number) => Math.min(high, Math.max(0, v));
    return [
      clamp(((e.clientX - box.left) / box.width) * status.width, status.width),
      clamp(
        ((e.clientY - box.top) / box.height) * status.height,
        status.height,
      ),
    ];
  }

  function down(e: PointerEvent<SVGSVGElement>) {
    if (!mode || busy) return;
    const point = at(e);
    if (mode === "cars") {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDrag([point, point]);
    } else if (mode === "area") setPoints([...points, point]);
    else if (!points.length) setPoints([point]);
    else saveMarks({ area: status.area, finish: [points[0], point] });
  }

  function up() {
    if (!drag) return;
    const [a, b] = drag;
    setDrag(undefined);
    const box = selectedBox(a, b, found);
    if (box) choose(box);
  }

  const [x, y, width, height] = drag ? dragBox(...drag) : [];
  return (
    <svg
      viewBox={`0 0 ${status.width} ${status.height}`}
      className={mode ? "marking" : ""}
      onPointerDown={down}
      onPointerMove={(e) => {
        if (drag) setDrag([drag[0], at(e)]);
      }}
      onPointerUp={up}
      onPointerCancel={() => setDrag(undefined)}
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

      {mode === "cars" ? (
        <>
          {found.map((box, i) => (
            <Outline key={i} box={box} />
          ))}
          {picks.map(({ bbox }, i) => (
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
