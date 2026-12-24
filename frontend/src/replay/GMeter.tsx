import { bySamples } from "./paths";
import type { Sample } from "../types";
import "./g-meter.css";

type Props = { samples: Sample[]; frame: number; fps: number; inset?: boolean };
type Reading = Sample & { g_lat: number; g_long: number; g_total: number };
const valid = (sample?: Sample): sample is Reading =>
  !!sample?.observed &&
  [sample.g_lat, sample.g_long, sample.g_total].every(Number.isFinite);

const radius = 55;
const historySeconds = 0.45;
const signed = (n?: number | null, digits = 2) => {
  if (n == null || !Number.isFinite(n)) return "—";
  const magnitude = Math.abs(n).toFixed(digits);
  return (+magnitude === 0 ? "" : n < 0 ? "−" : "+") + magnitude;
};

function indexSamples(samples: Sample[]) {
  // Use a single scale per car throughout replay, including when seeking.
  let peak = 1;
  const readings = new Map<number, Reading>();
  for (const sample of samples) {
    if (!valid(sample)) continue;
    readings.set(sample.frame, sample);
    peak = Math.max(peak, sample.g_total);
  }
  const limit = peak <= 2 ? Math.ceil(peak * 2) / 2 : Math.ceil(peak);
  const rings = limit <= 2 ? limit * 2 : Math.min(limit, 4);
  return { readings, limit, rings };
}

const meterIndex = bySamples(indexSamples);

export default function GMeter({ samples, frame, fps, inset = false }: Props) {
  const { readings, limit, rings } = meterIndex(samples);
  const current = readings.get(frame);
  const scale = radius / limit;
  // Plotted as the driver feels it: right in a left turn, up under braking.
  const x = (s: Reading) => -s.g_lat * scale;
  const y = (s: Reading) => s.g_long * scale;
  const trail = [];
  const length = Math.round(historySeconds * fps);
  let point = current;
  for (let age = 1; point && age <= length; age++) {
    const prev = readings.get(frame - age);
    if (!prev || point.state === "corrected" || point.state === "reacquired")
      break;
    trail.push(
      <line
        key={age}
        x1={x(prev)}
        y1={y(prev)}
        x2={x(point)}
        y2={y(point)}
        opacity={0.8 * (1 - (age - 1) / length)}
      />,
    );
    point = prev;
  }
  const help =
    "Estimated from the ground track. The dot shows the force a driver would feel: up when slowing, down when speeding up, right in a left turn. Positive lateral G and turn rate indicate a right turn. The outer ring is " +
    limit +
    " g.";
  return (
    <section
      className={inset ? "gm-inset" : "g-meter"}
      aria-label={inset ? "Camera G meter" : "Estimated G meter"}
      title={help}
    >
      <div className="gm-layout">
        <svg
          className="gm-plot"
          viewBox="-75 -75 150 150"
          role="img"
          aria-label={current ? help : "No G estimate on this frame"}
        >
          <circle r={radius} fill="#101318" stroke="#52606e" />
          {Array.from({ length: rings - 1 }, (_, i) => (
            <circle
              key={i}
              r={((i + 1) * radius) / rings}
              fill="none"
              stroke="#35404c"
            />
          ))}
          <path d="M-55 0H55 M0-55V55" stroke="#4a5663" strokeDasharray="2 3" />
          <path d="M-4 0H4 M0-4V4" stroke="#8793a2" />
          <g textAnchor="middle" fill="#b2bdcb">
            <text y="-62">DECEL</text>
            <text y="70">ACCEL</text>
            <text x="-65" y="3.5">
              L
            </text>
            <text x="65" y="3.5">
              R
            </text>
          </g>
          <text x="73" y="-53" textAnchor="end" fill="#9aa4b2">
            {limit} g
          </text>
          {current && (
            <>
              <g stroke="var(--cyan)" strokeWidth="2.3" strokeLinecap="round">
                {trail}
              </g>
              <g
                transform={`translate(${x(current)} ${y(current)})`}
              >
                <circle r={9} fill="currentColor" opacity=".18" />
                <circle
                  r={5}
                  fill="currentColor"
                  stroke="#101318"
                  strokeWidth="1.5"
                />
              </g>
            </>
          )}
        </svg>
        {inset ? (
          <strong>{current ? current.g_total.toFixed(2) : "—"} g</strong>
        ) : (
          <div className="gm-readings">
            <div className="gm-total">
              <h3>G meter</h3>
              <strong
                aria-label={
                  current
                    ? `Combined acceleration ${current.g_total.toFixed(2)} g`
                    : "Combined acceleration unavailable"
                }
              >
                {current ? current.g_total.toFixed(2) : "—"} <small>g</small>
              </strong>
            </div>
            <dl>
              <div>
                <dt>
                  Long<span>itudinal</span>
                </dt>
                <dd>
                  {signed(current?.g_long)} <small>g</small>
                </dd>
              </div>
              <div>
                <dt>
                  Lat<span>eral</span>
                </dt>
                <dd>
                  {signed(current?.g_lat)} <small>g</small>
                </dd>
              </div>
              <div>
                <dt>
                  Turn<span> rate</span>
                </dt>
                <dd>
                  {signed(current?.turn_rate_dps, 0)} <small>°/s</small>
                </dd>
              </div>
            </dl>
            <div className="gm-caption">
              {current ? "Estimated · + right turn" : "No estimate"}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
