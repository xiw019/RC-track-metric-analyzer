import { memo, type Dispatch, type SetStateAction } from "react";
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

// Keep native Tab order and find-in-page. Only changed groups need new buttons.
function sameBlock(a: Block, b: Block) {
  return (
    a.select === b.select &&
    a.start === b.start &&
    a.laps.length === b.laps.length &&
    (a.selected.size === colors.length) === (b.selected.size === colors.length) &&
    a.laps.every((lap, i) =>
      lap === b.laps[i] && a.selected.get(lap.id) === b.selected.get(lap.id),
    )
  );
}

const LapBlock = memo(function LapBlock({ laps, start, selected, select }: Block) {
  function toggle(lap: Lap) {
    select((prev) => {
      if (prev.some((x) => x.id === lap.id))
        return prev.filter((x) => x.id !== lap.id);
      return prev.length < colors.length ? [...prev, lap] : prev;
    });
  }
  return (
    <div
      className="lapBlock"
      style={laps.length === blockSize ? completeBlock : undefined}
    >
      {laps.map((lap, i) => {
        const color = selected.get(lap.id);
        return (
          <button
            key={lap.id}
            aria-pressed={!!color}
            disabled={!color && selected.size >= colors.length}
            onClick={() => toggle(lap)}
          >
            <i style={{ background: color }} />
            <span>Lap</span> {start + i + 1}{" "}
            <b>{lap.estimated ? "≈ " : ""}{lapTime(lap.duration)} s</b>
          </button>
        );
      })}
    </div>
  );
}, sameBlock);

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
          <strong translate="no">{row.name}</strong>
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
