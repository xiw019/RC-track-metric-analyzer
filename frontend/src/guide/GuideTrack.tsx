import { speedColor } from "../replay/speedColors";
import { racingLine } from "./racingLine";
import { stage, tileGrid, tilePoint } from "./tileScene";

// Every picture is rendered from the same 3D track. Studio's own marks are
// drawn on top so they match the app.
const pictures = {
  camera: new URL("./images/camera.webp", import.meta.url).href,
  overhead: new URL("./images/overhead.webp", import.meta.url).href,
  cars: new URL("./images/cars.webp", import.meta.url).href,
  track: new URL("./images/track.webp", import.meta.url).href,
};

const camera = tileGrid(false);
const map = tileGrid(true);

type View = "Camera" | "Auto grid" | "Overhead" | "Finish" | "Cars" | "Replay";

function Picture({ name }: { name: keyof typeof pictures }) {
  return <image href={pictures[name]} {...stage} />;
}

export default function GuideTrack({ view }: { view: View }) {
  if (view === "Camera") return <Picture name="camera" />;
  if (view === "Finish")
    return (
      <>
        <Picture name="overhead" />
        <FinishLine />
      </>
    );
  if (view === "Cars")
    return (
      <>
        <Picture name="cars" />
        <Selection x={95} y={151} name="White" color="#eef3fa" />
        <Selection x={345} y={125} name="Red" color="#fc786f" />
        <Selection x={204} y={70} />
      </>
    );
  if (view === "Replay")
    return (
      <>
        <Picture name="track" />
        <ReplayLine />
      </>
    );

  const flat = view === "Overhead";
  const { lines, tile, middle, marks } = flat ? map : camera;
  return (
    <>
      <Picture name={flat ? "overhead" : "camera"} />
      <path
        d={lines}
        stroke="var(--cyan)"
        strokeWidth="1.2"
        opacity={flat ? 0.6 : 0.75}
      />
      <polygon
        points={tile}
        fill="#69baff59"
        stroke="#90c8ff"
        strokeWidth="2.5"
      />
      {!flat &&
        marks.map(([x, y], i) => (
          <circle
            key={i}
            cx={x}
            cy={y}
            r="3"
            fill="var(--grid-mark)"
            stroke="#0a1521"
            strokeWidth="1.5"
          />
        ))}
      <text
        x={middle[0]}
        y={middle[1] + 4}
        textAnchor="middle"
        fontSize="12"
        fill="white"
        fontWeight="700"
      >
        50 cm
      </text>
    </>
  );
}

function FinishLine() {
  // The walls lie on tile seams and the lane is two tiles wide.
  const ends = [tilePoint(4, 2, true), tilePoint(4, 4, true)];
  return (
    <g textAnchor="middle" fontSize="13" fontWeight="700">
      <path
        d="M282 147l8 8-8 8m13-16 8 8-8 8"
        fill="none"
        stroke="white"
        strokeWidth="3"
      />
      <path d={`M${ends[0]}L${ends[1]}`} stroke="var(--amber)" strokeWidth="4" />
      {ends.map(([x, y], i) => (
        <g key={i} transform={`translate(${x} ${y})`}>
          <circle r="11" fill="var(--amber)" stroke="#161f2a" strokeWidth="2" />
          <text y="4.5" fill="#11161a">
            {i ? "B" : "A"}
          </text>
        </g>
      ))}
    </g>
  );
}

function Selection({
  x,
  y,
  name,
  color = "#c5cedb",
}: {
  x: number;
  y: number;
  name?: string;
  color?: string;
}) {
  return (
    <g transform={`translate(${x} ${y})`} fill={color}>
      <rect
        x="-28"
        y="-19"
        width="56"
        height="38"
        rx="3"
        stroke={color}
        strokeWidth="2"
        strokeDasharray={name ? undefined : "5 4"}
        fill="none"
      />
      {name && (
        <>
          <rect x="-29" y="-40" width="50" height="21" rx="4" />
          <text
            x="-4"
            y="-25"
            textAnchor="middle"
            fontWeight="700"
            fontSize="13"
            fill="#0c151c"
          >
            {name}
          </text>
        </>
      )}
    </g>
  );
}

const chart = { top: 264, height: 38, left: 14, width: 412 };
const chartPoint = (i: number) => [
  chart.left + (chart.width * i) / (racingLine.length - 1),
  chart.top + chart.height * (1 - racingLine[i][2]),
];
// Start the lap after the finish line, partway along the straight.
const cursor = 42;

function ReplayLine() {
  const [x, y] = racingLine[cursor];
  const [cx, cy] = chartPoint(cursor);
  return (
    <>
      <g strokeWidth="3.5" strokeLinecap="round">
        {racingLine.map(([x, y, speed], i) => {
          const next = racingLine[(i + 1) % racingLine.length];
          return (
            <path
              key={i}
              d={`M${x} ${y}L${next[0]} ${next[1]}`}
              stroke={speedColor(speed)}
            />
          );
        })}
      </g>
      <rect y="250" width="440" height="66" fill="#080e17" />
      <polyline
        points={racingLine.map((_, i) => chartPoint(i)).join(" ")}
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path d={`M${cx} 256V310`} stroke="#fff" strokeDasharray="3 3" />
      <g fill="white" stroke="#0a1521" strokeWidth="2">
        <circle cx={cx} cy={cy} r="4.5" />
        <circle cx={x} cy={y} r="6" />
      </g>
    </>
  );
}
