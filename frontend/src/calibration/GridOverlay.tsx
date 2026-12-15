import type { Video } from "../types";
import type { GridEdits } from "./useGridEdits";
import { usePointDrag } from "./usePointDrag";

export default function GridOverlay({
  edits,
  video,
  unit,
}: {
  edits: GridEdits;
  video: Video;
  unit: number;
}) {
  const { data, pending } = edits;
  const { drag, bind } = usePointDrag(video, pending ? undefined : edits.move);
  return (
    <g className="rp-grid-preview" fill="none">
      {data.lines.map((line, i) => (
        <polyline
          key={i}
          points={line.map((p) => p.join(",")).join(" ")}
          pointerEvents="none"
          stroke="var(--cyan)"
          opacity=".85"
          strokeWidth={1.35 * unit}
        />
      ))}
      {data.points.map(([x, y], i) => {
        const active = drag?.index === i;
        const [a, b] = active ? drag.point : [x, y];
        return (
          <g key={i} transform={"translate(" + a + " " + b + ")"}>
            <circle
              r={3 * unit}
              pointerEvents="none"
              fill={data.rejected.includes(i) ? "var(--negative)" : "var(--grid-mark)"}
              stroke="#101822"
              strokeWidth={unit}
            />
            <circle
              className="rp-grid-mark"
              r={10 * unit}
              fill="transparent"
              data-dragging={active}
              pointerEvents={pending ? "none" : "all"}
              strokeWidth={1.5 * unit}
              {...bind(i, x, y)}
            >
              <title>Drag point {i + 1}</title>
            </circle>
          </g>
        );
      })}
    </g>
  );
}
