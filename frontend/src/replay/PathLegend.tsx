import { PathModes, SpeedUnits, useReplayDisplay } from "./ReplayDisplay";
import {
  speedRamp,
  speedStops,
  speedTicks,
  trends,
  unknownSpeed,
  type DisplaySettings,
} from "./speedColors";

type LegendProps = {
  max: number | null;
  fraction: number | null;
  threshold: number;
};

export function PathLegend({ max, fraction, threshold }: LegendProps) {
  const { mode, unit } = useReplayDisplay();
  const ticks = max ? speedTicks(max, unit) : [];
  const label =
    mode === "trend"
      ? "Acceleration above +" +
        threshold +
        " m/s², slowing below −" +
        threshold +
        " m/s². Gray means no data."
      : max
        ? "Speed from 0 to " +
          ticks.at(-1) +
          " " +
          unit +
          ". Red, yellow, blue, then green. Gray means no data."
        : "No speed data";
  return (
    <div className="bv-display" data-mode={mode}>
      <PathModes />
      <div className="bv-legend" role="img" aria-label={label} title={label}>
        {mode === "trend" ? (
          <>
            {Object.entries(trends).map(([key, item]) => (
              <span key={key} className={"bv-key bv-" + key}>
                <i style={{ background: item.color }} />
                <span>{item.label}</span>
                <abbr title={item.label}>{item.short}</abbr>
              </span>
            ))}
            <small>±{threshold} m/s²</small>
          </>
        ) : (
          <>
            {max && (
              <div className="bv-ramp" style={{ background: speedRamp }}>
                {ticks.map((value, i) => (
                  <span
                    key={i}
                    style={{ left: (100 * i) / (ticks.length - 1) + "%" }}
                  >
                    {value}
                  </span>
                ))}
                {fraction !== null && (
                  <i style={{ left: fraction * 100 + "%" }} />
                )}
              </div>
            )}
            <span className="bv-key bv-unknown">
              <i style={{ background: unknownSpeed }} />
              {max ? "No data" : "No speed data"}
            </span>
          </>
        )}
      </div>
      {mode === "speed" && <SpeedUnits />}
    </div>
  );
}

// Export space is expressed in the same 1280 unit coordinates as the map footer.
export function paintLegend(
  ctx: CanvasRenderingContext2D,
  y: number,
  max: number | null,
  { mode, unit }: DisplaySettings,
) {
  ctx.save();
  if (mode === "trend") {
    Object.values(trends).forEach(({ label, color }, i) => {
      const x = [496, 657, 782, 919][i];
      ctx.fillStyle = color;
      ctx.fillRect(x, y + 41, 22, 5);
      ctx.fillStyle = "#edf2f9";
      ctx.fillText(label, x + 30, y + 44);
    });
  } else {
    if (max) {
      const ramp = ctx.createLinearGradient(498, 0, 870, 0);
      const ticks = speedTicks(max, unit);
      ctx.textAlign = "center";
      speedStops.forEach((color, i) => {
        const t = i / (speedStops.length - 1);
        ramp.addColorStop(t, color);
        ctx.fillText(ticks[i], 498 + t * 372, y + 59);
      });
      ctx.fillStyle = ramp;
      ctx.fillRect(498, y + 29, 372, 8);
    }
    ctx.fillStyle = unknownSpeed;
    ctx.fillRect(919, y + 41, 22, 5);
    ctx.textAlign = "left";
    ctx.fillText("No data", 949, y + 44);
  }
  ctx.restore();
}
