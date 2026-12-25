import type { PointerEvent } from "react";
import { Candidate } from "./LiveMetric";
import { type CameraDraft, type Status, type Point } from "./cameraState";

type Props = {
  status: Status;
  busy: boolean;
  draft?: CameraDraft;
  setDraft: (draft: CameraDraft) => void;
  saveMarks: (marks: { area: Point[]; finish: Point[] }) => void;
  chooseCar: (token: string) => void;
};

const path = (points: Point[]) => points.map((p) => p.join(",")).join(" ");

/** Track marks and selectable cars drawn over the picture during automatic timing. */
export default function CameraOverlay({
  status,
  busy,
  draft,
  setDraft,
  saveMarks,
  chooseCar,
}: Props) {
  const mode = draft?.mode;
  const points = draft?.points ?? [];
  const choices = status.choices ?? [];

  function down(e: PointerEvent<SVGSVGElement>) {
    if (!draft || busy || !e.isPrimary || e.button !== 0) return;
    const r = e.currentTarget.getBoundingClientRect();
    const point: Point = [
      Math.max(0, Math.min(status.width, (e.clientX - r.left) * status.width / r.width)),
      Math.max(0, Math.min(status.height, (e.clientY - r.top) * status.height / r.height)),
    ];
    if (draft.mode === "finish" && points.length)
      saveMarks({ area: status.area, finish: [points[0], point] });
    else setDraft({ mode: draft.mode, points: [...points, point] });
  }

  return (
    <svg
      viewBox={`0 0 ${status.width} ${status.height}`}
      className={mode ? "marking" : ""}
      onPointerDown={down}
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
    </svg>
  );
}
