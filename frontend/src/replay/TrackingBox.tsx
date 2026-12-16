import type { Tag } from "./tracking";
import { clamp } from "./clamp";
export default function TrackingBox({
  box,
  tag,
  color,
  name,
  unit,
  width,
  dashed = false,
  highlight = true,
}: {
  box: number[];
  tag?: Tag;
  color: string;
  name: string;
  unit: number;
  width: number;
  dashed?: boolean;
  highlight?: boolean;
}) {
  const [x, y, w, h] = box;
  // Allow room for wider glyphs and keep long names clear of nearby cars.
  const limit = Math.min(144, width / unit - 14);
  let label = "",
    size = 0;
  for (const char of name) {
    const advance = char.codePointAt(0)! > 255 ? 12 : 6.9;
    if (size + advance > limit - 12) {
      label += "…";
      size += 12;
      break;
    }
    label += char;
    size += advance;
  }
  const labelWidth = tag ? 24 * unit : Math.min(width, (size + 14) * unit);
  const lx = tag ? tag.x - labelWidth / 2 : clamp(x, 0, width - labelWidth),
    ly = tag
      ? tag.y - 10 * unit
      : y > 27 * unit
        ? y - 25 * unit
        : y + h + 4 * unit;
  const corner = Math.min(6 * unit, w / 2, h / 2);
  const corners = tag
    ? [
        corner,
        w - 2 * corner,
        2 * corner,
        h - 2 * corner,
        2 * corner,
        w - 2 * corner,
        2 * corner,
        h - 2 * corner,
        corner,
      ].join(" ")
    : undefined;
  return (
    <g opacity={highlight || tag ? 1 : 0.78}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={tag ? 0 : 2 * unit}
        strokeDasharray={corners}
        fill="none"
        stroke="#090e10"
        strokeOpacity=".8"
        strokeWidth={4 * unit}
      />
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={tag ? 0 : 2 * unit}
        fill="none"
        stroke={color}
        strokeWidth={2 * unit}
        strokeDasharray={dashed ? [4 * unit, 3 * unit].join(" ") : corners}
      />
      {tag && (
        <line
          x1={tag.fromX}
          y1={tag.fromY}
          x2={tag.x}
          y2={tag.y}
          stroke={color}
          strokeWidth={1.5 * unit}
        />
      )}
      <rect
        x={lx}
        y={ly}
        width={labelWidth}
        height={20 * unit}
        rx={4 * unit}
        fill={color}
        stroke={tag ? "#10151d" : undefined}
        strokeWidth={unit}
      />
      <text
        x={lx + labelWidth / 2}
        textAnchor="middle"
        y={ly + 14 * unit}
        fontSize={11 * unit}
        fontWeight="750"
        fontFamily="var(--mono)"
        fill="#0d1012"
      >
        {label}
      </text>
    </g>
  );
}
