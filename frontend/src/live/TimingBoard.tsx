import { seconds } from "../lapStats";
import { timingNote } from "./CameraBoard";
import {
  colors,
  freeSpace,
  hasRecentFrame,
  identifyingCount,
  policies,
  startLine,
  type LiveCar,
  type Status,
} from "./cameraState";
import "./timingBoard.css";

function CarTimes({ car, color }: { car: LiveCar; color: string }) {
  const last = car.laps.at(-1);
  return (
    <article>
      <h3>
        <i style={{ background: color }} />
        <span translate="no">{car.name}</span>
        <small>
          <span>{car.count ?? car.laps.length}</span> laps
        </small>
      </h3>
      <small>Last lap</small>
      <strong className="liveLast">
        {last?.estimated && "≈ "}
        {seconds(last?.time)}
      </strong>
      <dl>
        <div>
          <dt>Current lap</dt>
          <dd>{seconds(car.current, 1)}</dd>
        </div>
        <div>
          <dt>Best lap</dt>
          <dd className="liveBest">{seconds(car.best)}</dd>
        </div>
      </dl>
      {car.review && <small className="liveWarn">Check identity</small>}
      {!car.position?.observed && (
        <small className="liveWarn">Out of view</small>
      )}
    </article>
  );
}

const localClock = new Intl.DateTimeFormat("en-GB", { timeStyle: "medium" });

function lastSave(health: Status["timing_health"]) {
  if (!health) return "Unknown";
  if (health.saved_at == null) return "Not yet saved";
  return localClock.format(health.saved_at * 1000);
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
  const line = startLine(status);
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
      {line && <p role="status">{line}</p>}
      {stale || !hasRecentFrame(status) ? (
        <p className="liveWarn">Live times unavailable</p>
      ) : (
        <div className="liveBoard timingCars">
          {cars.map(({ car, color }) => (
            <CarTimes key={car.id} car={car} color={color} />
          ))}
          {!cars.length && !identifyingCount(status) && (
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
