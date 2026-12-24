import { vehicleLabel } from "../../VehicleOptions";
import { memo, type CSSProperties, type Dispatch, type SetStateAction } from "react";
import { lapTime } from "../../lapStats";
import type { Lap, Row } from "./runRows";

export const colors = ["#51c6ff", "#ffab41", "#54ce90", "#ed74ac", "#b39bff", "#e86653"];
const blockSize = 32;
// Leave the growing tail in normal layout so an offscreen append changes
// scroll height immediately, including when another car is in view.
const completeBlock = {
  contentVisibility: "auto",
  containIntrinsicBlockSize: `calc(${blockSize} * var(--lap-step) - 4px)`,
} as const;
type Select = Dispatch<SetStateAction<Lap[]>>;
type Block = {
  laps: Lap[];
  start: number;
  selected: Map<string, string>;
  select: Select;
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
    a.select === b.select &&
    a.start === b.start &&
    a.laps.length === b.laps.length &&
    a.limited === b.limited &&
    a.laps.every((lap, i) =>
      lap === b.laps[i] && a.selected.get(lap.id) === b.selected.get(lap.id),
    )
  );
}

const LapButtons = memo(function LapButtons({ laps, start, selected, select, limited }: Buttons) {
  function toggle(lap: Lap) {
    select((prev) => {
      if (prev.some((x) => x.id === lap.id))
        return prev.filter((x) => x.id !== lap.id);
      return prev.length < colors.length ? [...prev, lap] : prev;
    });
  }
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
        <b>{`${lap.estimated ? "≈ " : ""}${lapTime(lap.duration)} s`}</b>
      </button>
    );
  });
}, sameButtons);

export const LapPicker = memo(function LapPicker({
  rows,
  chosen,
  select,
}: {
  rows: Row[];
  chosen: Lap[];
  select: Select;
}) {
  const selected = new Map(chosen.map((lap, i) => [lap.id, colors[i]]));
  return (
    <div className="runLaps">
      <div>
        <span>Compare up to six laps</span>{" "}
        <button onClick={() => select([])}>Clear</button>
      </div>
      {rows.map((row) => (
        <section key={row.id}>
          <strong translate="no">{vehicleLabel(row.label)}</strong>
          {Array.from({ length: Math.ceil(row.laps.length / blockSize) }, (_, i) => {
            const start = i * blockSize;
            return (
              <LapBlock
                key={start}
                start={start}
                laps={row.laps.slice(start, start + blockSize)}
                selected={selected}
                select={select}
              />
            );
          })}
        </section>
      ))}
    </div>
  );
});
