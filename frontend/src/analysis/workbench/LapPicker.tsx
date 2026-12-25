import { vehicleLabel } from "../../vehicles/VehicleOptions";
import { memo, type CSSProperties } from "react";
import { num } from "../../format";
import type { Row, RunLap } from "../metrics";

export const colors = ["#51c6ff", "#ffab41", "#54ce90", "#ed74ac", "#b39bff", "#e86653"];
const blockSize = 32;
// Leave the growing tail in normal layout so an offscreen append changes
// scroll height immediately, including when another car is in view.
const completeBlock = {
  contentVisibility: "auto",
  containIntrinsicBlockSize: `calc(${blockSize} * var(--lap-step) - 4px)`,
} as const;
type Block = {
  laps: RunLap[];
  start: number;
  selected: ReadonlyMap<string, string>;
  toggle: (lap: RunLap) => void;
};

// At the limit, disable a whole group unless it contains a lap the driver can remove.
function LapBlock(props: Block) {
  const { laps, selected } = props;
  const full = selected.size >= colors.length;
  const disabled = full && !laps.some((lap) => selected.has(lap.id));
  return (
    <fieldset
      className="lapBlock"
      disabled={disabled}
      style={laps.length === blockSize ? completeBlock : undefined}
    >
      <LapButtons {...props} limited={full && !disabled} />
    </fieldset>
  );
}

type Buttons = Block & { limited: boolean };
function sameButtons(a: Buttons, b: Buttons) {
  return (
    a.toggle === b.toggle &&
    a.start === b.start &&
    a.laps.length === b.laps.length &&
    a.limited === b.limited &&
    a.laps.every((lap, i) =>
      lap.id === b.laps[i].id && lap.duration === b.laps[i].duration && a.selected.get(lap.id) === b.selected.get(lap.id),
    )
  );
}

const LapButtons = memo(function LapButtons({ laps, start, selected, toggle, limited }: Buttons) {
  return laps.map((lap, i) => {
    const color = selected.get(lap.id);
    return (
      <button
        key={lap.id}
        aria-pressed={!!color}
        disabled={limited && !color}
        style={color ? ({ "--lap-color": color } as CSSProperties) : undefined}
        onClick={() => toggle(lap)}
      >
        Lap {start + i + 1}{" "}
        <b>{`${lap.estimated ? "≈ " : ""}${num(lap.duration)} s`}</b>
      </button>
    );
  });
}, sameButtons);

export const LapPicker = memo(function LapPicker({
  rows,
  selected,
  toggle,
  clear,
}: Pick<Block, "selected" | "toggle"> & {
  rows: Row[];
  clear: () => void;
}) {
  return (
    <div className="runLaps">
      <div>
        <span>Compare up to six laps</span>{" "}
        <button onClick={clear}>Clear</button>
      </div>
      {rows.map((row) => (
        <section key={row.vehicle_id}>
          <strong translate="no">{vehicleLabel(row.label)}</strong>
          {Array.from({ length: Math.ceil(row.runLaps.length / blockSize) }, (_, i) => {
            const start = i * blockSize;
            return (
              <LapBlock
                key={start}
                start={start}
                laps={row.runLaps.slice(start, start + blockSize)}
                selected={selected}
                toggle={toggle}
              />
            );
          })}
        </section>
      ))}
    </div>
  );
});
