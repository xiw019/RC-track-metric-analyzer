import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  Film,
  Flag,
  Pencil,
  Plus,
  Timer,
  TriangleAlert,
  Trophy,
} from "lucide-react";
import type { Lap, ResultCar } from "../types";
import { crossingElapsed, fastest, lapAt } from "./records";
import { seconds } from "./chrono";
import "./lap-timing.css";

type Props = {
  car: ResultCar;
  frame: number;
  fps: number;
  selected?: Lap;
  onSelect: (lap?: Lap) => void;
  onFinish?: () => void;
  hasFinish: boolean;
  locked?: boolean;
};

const isEstimated = (lap: Lap) =>
  lap.estimated || lap.start_estimated || lap.end_estimated;

function gapNote(lap: Lap) {
  if (isEstimated(lap)) {
    const crossing =
      lap.start_estimated && lap.end_estimated
        ? "start and finish times"
        : lap.start_estimated
          ? "start time"
          : lap.end_estimated
            ? "finish time"
            : "crossing time";
    return (
      " · Estimated " +
      crossing +
      " assuming constant speed through the tracking gap."
    );
  }
  if (!lap.has_gaps) return "";
  const count = lap.missing_frames;
  const detail = count
    ? count + (count === 1 ? " frame missing" : " frames missing")
    : "Tracking was interrupted";
  return " · Both crossings were observed. " + detail + " between them.";
}

function TimingMark({ lap }: { lap: Lap }) {
  if (isEstimated(lap)) return <span className="lt-estimate">Est.</span>;
  return lap.has_gaps ? <TriangleAlert size={13} className="lt-gap" /> : null;
}

function FinishButton({
  hasFinish,
  onFinish,
  locked,
}: Pick<Props, "hasFinish" | "onFinish" | "locked">) {
  if (!onFinish) return null;
  return (
    <button
      type="button"
      className="lt-finish"
      disabled={locked}
      onClick={onFinish}
    >
      {hasFinish ? <Pencil size={13} /> : <Plus size={15} />}
      {hasFinish ? "Edit finish line" : "Add finish line"}
    </button>
  );
}

type PickerProps = Pick<Props, "onSelect" | "locked"> & {
  laps: Lap[];
  best: Lap;
  active?: number;
  picked?: number;
};

const LapPicker = memo(function LapPicker({
  laps,
  best,
  active,
  picked,
  onSelect,
  locked,
}: PickerProps) {
  const rail = useRef<HTMLDivElement>(null);
  const [arrows, setArrows] = useState({ back: false, forward: false });
  const current = picked ?? active;

  useEffect(() => {
    const el = rail.current!;
    const measure = () => {
      const back = el.scrollLeft > 1;
      const forward = el.scrollLeft + el.clientWidth < el.scrollWidth - 1;
      setArrows((old) =>
        back === old.back && forward === old.forward ? old : { back, forward },
      );
    };
    const resize = new ResizeObserver(measure);
    resize.observe(el);
    el.addEventListener("scroll", measure);
    measure();
    return () => {
      resize.disconnect();
      el.removeEventListener("scroll", measure);
    };
  }, [laps]);

  // Only scroll the lap strip. The playhead must not pull the page away
  // from the camera or telemetry when the car crosses the line.
  useEffect(() => {
    const el = rail.current!;
    const index = laps.findIndex((l) => l.lap_number === current);
    const item = el.children[index] as HTMLElement | undefined;
    if (!item) return;
    const left = item.offsetLeft;
    const right = left + item.offsetWidth;
    if (left < el.scrollLeft || right > el.scrollLeft + el.clientWidth)
      el.scrollLeft = left;
  }, [laps, current, arrows.back || arrows.forward]);

  const slide = (sign: number) => {
    const el = rail.current!;
    el.scrollBy({
      left: sign * Math.max(100, el.clientWidth - 45),
      behavior: "smooth",
    });
  };
  const overflow = arrows.back || arrows.forward;
  return (
    <div className="lt-picker" role="group" aria-label="Replay range">
      <button
        type="button"
        className="lt-full"
        disabled={locked}
        aria-pressed={picked == null}
        onClick={() => onSelect()}
        title="Return to the full recording"
      >
        <Film size={16} />
        Full session
      </button>
      {overflow && (
        <button
          type="button"
          className="lt-arrow"
          aria-label="Earlier laps"
          disabled={!arrows.back}
          onClick={() => slide(-1)}
        >
          <ChevronLeft size={16} />
        </button>
      )}
      <div className="lt-rail" ref={rail}>
        {laps.map((lap) => {
          const n = lap.lap_number;
          const tied = lap.lap_time === best.lap_time;
          const diff = lap.lap_time - best.lap_time;
          const delta = diff < 0.001 ? "<0.001 s" : "+" + seconds(diff);
          const detail = tied
            ? "Fastest lap"
            : diff < 0.001
              ? "Less than 0.001 s behind fastest"
              : seconds(diff) + " s behind fastest";
          const label = `Replay lap ${n} · ${seconds(lap.lap_time)} s · ${detail}${gapNote(lap)}`;
          return (
            <button
              key={n}
              type="button"
              className="lt-lap"
              disabled={locked}
              aria-pressed={picked === n}
              aria-current={active === n ? "time" : undefined}
              aria-label={label}
              title={label}
              onClick={() => onSelect(lap)}
            >
              <span className="lt-lap-label">
                <span>Lap {n}</span>
                <TimingMark lap={lap} />
                <span className={tied ? "lt-fastest" : "lt-delta"}>
                  {tied ? "Best" : delta}
                </span>
              </span>
              <strong>
                {seconds(lap.lap_time)} <small>s</small>
              </strong>
            </button>
          );
        })}
      </div>
      {overflow && (
        <button
          type="button"
          className="lt-arrow"
          aria-label="Later laps"
          disabled={!arrows.forward}
          onClick={() => slide(1)}
        >
          <ChevronRight size={16} />
        </button>
      )}
    </div>
  );
});

export default function LapTiming({
  car,
  frame,
  fps,
  selected,
  onSelect,
  onFinish,
  hasFinish,
  locked,
}: Props) {
  const laps = useMemo(
    () =>
      car.laps.filter(
        (lap) =>
          Number.isFinite(lap.lap_time) &&
          lap.lap_time > 0 &&
          lap.start_frame < lap.end_frame,
      ),
    [car.laps],
  );
  const best = useMemo(() => fastest({ laps }), [laps]);
  const finish = <FinishButton {...{ hasFinish, onFinish, locked }} />;
  if (!best) {
    return (
      <section className="lap-timing" aria-label="Lap timing">
        <div className="lt-empty">
          <h2>
            <Flag size={17} />
            Lap times
          </h2>
          <p>
            {hasFinish
              ? "No complete lap yet. Timing needs two crossings in the same direction."
              : onFinish
                ? "Draw a finish line across one lane to time laps."
                : "No finish line was set for this recording."}
          </p>
          {finish}
        </div>
      </section>
    );
  }

  const picked = selected && laps.find((lap) => lap.lap_number === selected.lap_number);
  const current = lapAt({ laps }, frame, picked);
  const active = current && frame >= current.start_frame && frame <= current.end_frame ? current : undefined;
  const elapsed = active && fps > 0 ? crossingElapsed(active, frame, fps) : null;
  const jump = `Replay fastest lap ${best.lap_number} · ${seconds(best.lap_time)} s${gapNote(best)}`;

  return (
    <section className="lap-timing" aria-label="Lap timing">
      <div className="lt-content">
        <div className="lt-title">
          <h2>
            <Flag size={17} />
            Lap times <span>{laps.length}</span>
          </h2>
          {finish}
        </div>
        <div
          className="lt-clock"
          title={
            active
              ? "Elapsed time in lap " + active.lap_number + gapNote(active)
              : "Outside a timed lap"
          }
        >
          <span className="lt-label">
            <Timer size={14} />
            {active ? (
              <>
                Lap {active.lap_number}
                {isEstimated(active) ? <TimingMark lap={active} /> : " elapsed"}
              </>
            ) : (
              "Lap clock"
            )}
          </span>
          <strong>
            {elapsed == null ? "—" : seconds(elapsed)} <small>s</small>
          </strong>
          <div className="lt-progress" aria-hidden="true">
            <i
              style={{
                transform:
                  "scaleX(" +
                  (active && elapsed != null ? elapsed / active.lap_time : 0) +
                  ")",
              }}
            />
          </div>
        </div>
        <button
          type="button"
          className="lt-best"
          disabled={locked}
          aria-label={jump}
          title={jump}
          onClick={() => onSelect(best)}
        >
          <span className="lt-label">
            <Trophy size={14} />
            Fastest · L{best.lap_number}
            <TimingMark lap={best} />
          </span>
          <strong>
            {seconds(best.lap_time)} <small>s</small>
            <ArrowUpRight size={15} />
          </strong>
        </button>
        <LapPicker
          laps={laps}
          best={best}
          active={active?.lap_number}
          picked={picked?.lap_number}
          onSelect={onSelect}
          locked={locked}
        />
      </div>
    </section>
  );
}
