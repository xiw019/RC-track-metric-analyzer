import type { Step } from "./flow";
import { speedStops } from "../replay/speedColors";

const circuit =
  "M68 50H250a36 36 0 0 1 0 72h-31c-35 0-32 30-68 30H68a35 35 0 0 1-35-35V85a35 35 0 0 1 35-35Z";
const green = "#69d4b1";
const cyan = "var(--cyan)";

function MiniCar({
  x,
  name,
  color,
  selected,
}: {
  x: number;
  name: string;
  color: string;
  selected: boolean;
}) {
  return (
    <g transform={`translate(${x} 50)`}>
      <rect
        x="-16"
        y="-9"
        width="33"
        height="18"
        rx="5"
        fill="#0007"
        transform="translate(1 2)"
      />
      <rect x="-16" y="-9" width="33" height="18" rx="5" fill={color} />
      <path d="M-11-5L-6-7V7L-11 5ZM3-7L9-5V5L3 7Z" fill="#131b22" />
      <path d="M14-6v4m0 4v4" stroke="#fff" strokeWidth="2" />
      {selected && (
        <>
          <rect
            x="-22"
            y="-15"
            width="45"
            height="30"
            rx="3"
            stroke={color}
            strokeWidth="2"
            fill="none"
          />
          <rect x="-22" y="-33" width="53" height="18" rx="3" fill={color} />
          <text x="4" y="-20" fill="#10151a" fontSize="12">
            {name}
          </text>
        </>
      )}
    </g>
  );
}

// Reuse the same bend, cars and direction so each step adds one visual cue.
export default function TrackExample({ step }: { step: Step }) {
  return (
    <svg
      viewBox="0 0 320 198"
      aria-hidden="true"
      className="tour-example"
      textAnchor="middle"
      fontSize="13"
      fontWeight="650"
      fill="#f1f4f7"
    >
      <defs>
        <linearGradient id="tour-speed" x2="50%" spreadMethod="reflect">
          {speedStops.map((color, i) => (
            <stop key={color} offset={i / (speedStops.length - 1)} stopColor={color} />
          ))}
        </linearGradient>
        <pattern
          id="tour-tiles"
          patternUnits="userSpaceOnUse"
          width="36"
          height="36"
        >
          <path
            d="M0 36V0H36"
            stroke={cyan}
            opacity=".8"
            fill="none"
            strokeWidth="1.5"
          />
        </pattern>
        <pattern
          id="tour-checks"
          patternUnits="userSpaceOnUse"
          width="8"
          height="8"
        >
          <rect width="8" height="8" fill="#fff" />
          <path d="M0 0H4V4H0ZM4 4H8V8H4Z" fill="#0d1519" />
        </pattern>
      </defs>
      <g fill="none">
        <path
          d={circuit}
          stroke="#090b10"
          strokeWidth="45"
          transform="translate(0 3)"
        />
        <path d={circuit} stroke="#8d9ba8" strokeWidth="41" />
        <path d={circuit} stroke="#353f4b" strokeWidth="35" />
        <path
          d={circuit}
          stroke="#89939f"
          strokeWidth="1.5"
          strokeDasharray="7 7"
        />
        <path
          d="M250 31a55 55 0 0 1 0 110M68 171a54 54 0 0 1-54-54"
          stroke="#ef6e68"
          strokeWidth="4"
          strokeDasharray="7 7"
        />
        {step === "Replay" && (
          <path d={circuit} stroke="url(#tour-speed)" strokeWidth="3.5" />
        )}
      </g>
      <MiniCar x={96} name="Green" color={green} selected={step === "Cars"} />
      <MiniCar x={218} name="Red" color="#fa9186" selected={step === "Cars"} />
      {step === "Video" && (
        <>
          <path
            d="M14 37V14H37M283 14H306V37M14 161V184H37M283 184H306V161"
            stroke="#ddd"
            fill="none"
            strokeWidth="2"
          />
          <circle cx="130" cy="99" r="5" fill="#ff6868" />
          <text x="159" y="104" letterSpacing="1">
            REC
          </text>
        </>
      )}
      {step === "Scale" && (
        <>
          <rect width="320" height="198" fill="url(#tour-tiles)" />
          <rect
            x="144"
            y="72"
            width="36"
            height="36"
            fill="var(--accent-tint)"
            stroke="var(--grid-mark)"
            strokeWidth="2"
          />
          {[144, 180].map((x) =>
            [72, 108].map((y) => (
              <circle
                key={x + "," + y}
                cx={x}
                cy={y}
                r="4.5"
                fill="var(--grid-mark)"
                stroke="#101822"
                strokeWidth="2"
              />
            )),
          )}
          <rect x="132" y="114" width="60" height="23" rx="5" fill="#13181e" />
          <text x="162" y="130" fill="var(--grid-mark)">
            50 cm
          </text>
        </>
      )}
      {step === "Finish" && (
        <>
          <rect
            x="152"
            y="32"
            width="16"
            height="36"
            fill="url(#tour-checks)"
          />
          <path d="M160 30V70" stroke="var(--amber)" strokeWidth="2" />
          <path
            d="m124 43 7 7-7 7m10-14 7 7-7 7"
            stroke="white"
            strokeWidth="2"
            fill="none"
          />
          {[
            ["A", 24],
            ["B", 76],
          ].map(([label, y]) => (
            <g key={label} transform={`translate(160 ${y})`}>
              <circle r="11" fill="var(--amber)" />
              <text y="4.5" fill="#11161a">
                {label}
              </text>
            </g>
          ))}
        </>
      )}
      {step === "Replay" && (
        <>
          <rect x="62" y="84" width="139" height="38" rx="5" fill="#080c12" />
          <path
            d="M69 114L82 102 97 110 109 92 126 96 137 109 149 110 166 94 188 99"
            fill="none"
            stroke={cyan}
            strokeWidth="2.5"
            strokeLinejoin="round"
          />
          <path d="M109 86V120" stroke="#fff9" />
          <circle cx="109" cy="92" r="4" fill="white" />
        </>
      )}
    </svg>
  );
}
