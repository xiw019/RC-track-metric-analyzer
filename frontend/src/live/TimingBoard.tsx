import { useEffect, useRef, useState } from "react";
import { CarTimes, timingNote } from "./CameraBoard";
import {
  colors,
  freeSpace,
  hasRecentFrame,
  policies,
  type Status,
} from "./cameraState";
import "./timingBoard.css";

const localClock = new Intl.DateTimeFormat("en-GB", { timeStyle: "medium" });

function lastSave(health: Status["timing_health"]) {
  if (!health) return "Unknown";
  if (health.saved_at == null) return "Not yet saved";
  return localClock.format(health.saved_at * 1000);
}

export function useTimingBoard(
  status: Status | null | undefined,
  stopped: boolean,
  busy: boolean,
) {
  const canFocus = !!(status?.automatic && status.tracking && !stopped);
  const boardToggle = useRef<HTMLButtonElement>(null);
  const [focused, setFocused] = useState(false);
  const board = canFocus && focused;
  useEffect(() => {
    setFocused(false);
  }, [canFocus, status?.activity_id, status?.run_id]);
  useEffect(() => {
    if (!board) return;
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.isComposing || event.defaultPrevented)
        return;
      if (
        document.querySelector(
          'dialog[open], [role="dialog"][aria-modal="true"]',
        )
      )
        return;
      event.stopPropagation();
      setFocused(false);
      boardToggle.current?.focus();
    }
    window.addEventListener("keydown", escape, true);
    return () => window.removeEventListener("keydown", escape, true);
  }, [board]);

  const toggle = canFocus && (
    <button
      ref={boardToggle}
      aria-pressed={board}
      disabled={busy}
      onClick={() => setFocused(!board)}
    >
      {board ? "Back to camera" : "Timing board"}
    </button>
  );
  return { board, toggle };
}

export default function TimingBoard({
  status,
  stale,
}: {
  status: Status;
  stale: boolean;
}) {
  const health = status.timing_health;
  const exits = health?.exits ?? [];
  const cars = status.cars.map((car, i) => ({
    car,
    color: colors[i % colors.length],
  }));
  cars.sort((a, b) => a.car.id - b.car.id);
  return (
    <section className="timingBoard" aria-label="Timing board">
      <div className="timingHealth">
        <b>{policies[status.storage ?? "continuous"]}</b>
        <div>
          <span>Last timing save</span> <b>{lastSave(health)}</b>
        </div>
        <div>
          <span>Free disk space</span>{" "}
          <b className={health?.free_bytes === 0 ? "liveWarn" : ""}>
            {freeSpace(stale ? null : health?.free_bytes)}
          </b>
        </div>
      </div>
      {stale || !hasRecentFrame(status) ? (
        <p className="liveWarn">Live times unavailable</p>
      ) : (
        <div className="liveBoard timingCars">
          {cars.map(({ car, color }) => (
            <CarTimes key={car.id} car={car} color={color} focused />
          ))}
          {!cars.length && (
            <p>
              {status.selected_only
                ? "Return to the camera to select a car."
                : "Waiting for cars…"}
            </p>
          )}
        </div>
      )}
      {!!exits.length && (
        <div className="timingExits">
          <b>Recent exits</b>
          {exits.map(({ id, count, review }, i) => (
            <span key={i}>
              <b>#{id}</b> · {count} <span>laps</span>
              {review && <small className="liveWarn">Check identity</small>}
            </span>
          ))}
        </div>
      )}
      <small>{timingNote(status)}</small>
    </section>
  );
}
