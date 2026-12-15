import type { Point } from "../types";
import { tileScene } from "./tileScene";
import { speedStops } from "../replay/speedColors";

const camera = tileScene(false);
const map = tileScene(true);

function ModelCar({
  at,
  angle,
  color,
}: {
  at: Point;
  angle: number;
  color: string;
}) {
  return (
    <g transform={`translate(${at}) rotate(${angle})`}>
      <rect x="-14" y="-7" width="29" height="17" rx="5" fill="#020814ac" />
      <rect x="-14" y="-8" width="28" height="16" rx="5" fill={color} />
      <path d="M-10-5h3V5h-3ZM3-6L8-4V4L3 6Z" fill="#16212f" />
      <path d="M12-5v3m0 4v3" stroke="white" strokeWidth="2" />
    </g>
  );
}

type View = "Camera" | "Auto grid" | "Overhead" | "Finish" | "Cars" | "Replay";

export default function GuideTrack({ view }: { view: View }) {
  const flat = view === "Overhead" || view === "Finish" || view === "Replay";
  const scene = flat ? map : camera;
  const { board, lines, edges, tile, target, left, right } = scene;
  const middle = (left[0] + right[0]) / 2;
  return (
    <>
      <defs>
        <pattern
          id="practice-checks"
          width="12"
          height="12"
          patternUnits="userSpaceOnUse"
        >
          <rect width="12" height="12" fill="#edf2f9" />
          <path d="M0 0H6V6H0ZM6 6H12V12H6Z" fill="#111722" />
        </pattern>
        <linearGradient id="practice-mat" x2="0" y2="1">
          <stop stopColor="#465467" />
          <stop offset="1" stopColor="#24303f" />
        </linearGradient>
      </defs>
      <polygon points={board} fill="#080e16" transform="translate(0 5)" />
      <polygon points={board} stroke="#556477" fill="url(#practice-mat)" />
      <path d={edges} fill="#080e163d" fillRule="evenodd" />
      <path d={lines} stroke="#0d141f" strokeWidth="1.7" />
      <path d={lines} stroke="#ffffff25" transform="translate(0 1.4)" />
      <polygon points={scene.finish} fill="url(#practice-checks)" />
      <g strokeWidth="5" fill="none">
        <path
          d={edges}
          transform="translate(0 2)"
          stroke="#050c17b8"
          strokeWidth="7"
        />
        <path d={edges} stroke="#dbe6f2" />
        <path d={edges} stroke="#ef6967" strokeDasharray="15 15" />
      </g>
      {view === "Replay" && <ReplayLine />}
      <ModelCar at={scene.green} color="#69d4b1" angle={flat ? 128 : 143} />
      <ModelCar at={scene.red} color="#fc786f" angle={flat ? 0 : 3} />
      {view === "Cars" && (
        <>
          <Selection at={scene.green} name="Green" color="#69d4b1" />
          <Selection at={scene.red} name="Red" color="#fc786f" />
        </>
      )}
      {view === "Finish" && <FinishLine />}
      {(view === "Auto grid" || view === "Overhead") && (
        <>
          <path
            d={lines}
            stroke="var(--cyan)"
            strokeWidth="1.4"
            opacity={flat ? 0.52 : 0.9}
          />
          <polygon
            points={tile}
            fill="#69baff47"
            stroke="#90c8ff"
            strokeWidth="2.5"
          />
          {!flat &&
            scene.marks.map(([x, y], i) => (
              <circle
                key={i}
                cx={x}
                cy={y}
                r="4"
                fill="var(--grid-mark)"
                stroke="#0a1521"
                strokeWidth="2"
              />
            ))}
          <circle
            cx={target[0]}
            cy={target[1]}
            r="4"
            fill="white"
            stroke="#101822"
            strokeWidth="2"
          />
          <path
            d={`M${left[0]} 218v9m0-5H${right[0]}m0-4v9`}
            stroke="#a8d5ff"
            strokeWidth="1.6"
          />
          <text
            x={middle}
            y="243"
            textAnchor="middle"
            fontSize="15"
            fill="#c5e3ff"
            fontWeight="650"
          >
            50 cm
          </text>
        </>
      )}
    </>
  );
}

function FinishLine() {
  return (
    <g
      transform="translate(285 179)"
      textAnchor="middle"
      fontSize="13"
      fontWeight="700"
    >
      <path
        d="M-54-7l8 7-8 7m12-14 8 7-8 7"
        fill="none"
        stroke="white"
        strokeWidth="3"
      />
      <path d="M0-22V22" stroke="var(--amber)" strokeWidth="3" />
      {[-22, 22].map((y, i) => (
        <g key={y} transform={`translate(0 ${y})`}>
          <circle r="11" fill="var(--amber)" stroke="#161f2a" strokeWidth="2" />
          <text y="4" fill="#11161a">
            {i === 0 ? "A" : "B"}
          </text>
        </g>
      ))}
    </g>
  );
}

function Selection({
  at,
  name,
  color,
}: {
  at: Point;
  name: string;
  color: string;
}) {
  return (
    <g transform={`translate(${at})`} fill={color}>
      <rect
        x="-22"
        y="-18"
        width="44"
        height="36"
        rx="3"
        stroke={color}
        strokeWidth="2"
        fill="none"
      />
      <rect x="-22" y="-39" width="58" height="22" rx="4" />
      <text
        x="7"
        y="-23"
        textAnchor="middle"
        fontWeight="700"
        fontSize="14"
        fill="#0c151c"
      >
        {name}
      </text>
    </g>
  );
}

function ReplayLine() {
  return (
    <>
      <linearGradient id="tour-speed" x2="50%" spreadMethod="reflect">
        {speedStops.map((color, i) => (
          <stop
            key={color}
            offset={i / (speedStops.length - 1)}
            stopColor={color}
          />
        ))}
      </linearGradient>
      <path
        d="M156 179H315Q348 179 348 146V80C348 30 284 28 268 74C254 129 184 129 172 74C159 28 92 30 92 80V146Q92 179 128 179Z"
        fill="none"
        stroke="url(#tour-speed)"
        strokeWidth="3.5"
      />
      <rect x="60" y="221" width="320" height="44" rx="6" fill="#080e17" />
      <path
        d="M72 249L92 247 111 255 127 241 156 233 187 255 210 251 243 234 272 253 283 255 305 249 330 232 346 243 368 247"
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path d="M156 191V262" stroke="#fff" strokeDasharray="3 3" opacity=".8" />
      <circle cx="156" cy="233" r="4" fill="white" />
    </>
  );
}
