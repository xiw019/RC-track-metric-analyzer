import type { Car } from "../types";
import { seconds } from "../lapStats";
import {
  colors,
  emptyBoard,
  pickCar,
  policies,
  type Status,
  type LiveCar,
} from "./cameraState";

type Props = {
  status: Status;
  picks: Car[];
  setPicks: (picks: Car[]) => void;
};

function ManualPicks({ status, picks, setPicks }: Props) {
  const roster = status.roster ?? [];
  function replace(i: number, next: Car) {
    setPicks(picks.map((p, j) => (i === j ? next : p)));
  }
  return picks.map((pick, i) => (
    <label key={i}>
      <i style={{ background: colors[i % colors.length] }} />
      {!!roster.length && (
        <select
          aria-label="Resume car"
          value={roster.some((c) => c.id === pick.id) ? pick.id : ""}
          onChange={(e) =>
            replace(
              i,
              pickCar(pick.bbox, roster, picks, Number(e.target.value)),
            )
          }
        >
          <option value="" disabled={!pick.id}>
            New car identity
          </option>
          {roster.map((c) => (
            <option
              translate="no"
              key={c.id}
              value={c.id}
              disabled={picks.some((p, j) => j !== i && p.id === c.id)}
            >
              #{c.id} {c.name} ({c.count})
            </option>
          ))}
        </select>
      )}
      <input
        aria-label="Car name"
        maxLength={40}
        value={pick.name}
        onChange={(e) => replace(i, { ...pick, name: e.target.value })}
      />
    </label>
  ));
}

export function CarTimes({
  car,
  color,
  focused = false,
}: {
  car: LiveCar;
  color: string;
  focused?: boolean;
}) {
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
      {focused && <small>Last lap</small>}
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
      {focused && !car.position?.observed && (
        <small className="liveWarn">Out of view</small>
      )}
      {!focused && (
        <ol reversed>
          {car.laps
            .slice(-8)
            .reverse()
            .map((lap) => (
              <li key={lap.number} value={lap.number}>
                <span>{lap.number}</span>
                <b className={lap.time === car.best ? "liveBest" : ""}>
                  {lap.estimated && "≈ "}
                  {seconds(lap.time)}
                </b>
              </li>
            ))}
        </ol>
      )}
    </article>
  );
}

function BoardContents(props: Props) {
  const { status, picks } = props;
  if (status.run_id) return null;
  if (picks.length) return <ManualPicks {...props} />;
  if (status.cars.length)
    return status.cars.map((car, i) => (
      <CarTimes key={car.id} car={car} color={colors[i % colors.length]} />
    ));
  const message = emptyBoard(status);
  return message ? <p>{message}</p> : null;
}

export function timingNote(status: Status) {
  if (status.preview_id)
    return "Stop and save after at least two seconds of recording to create a run.";
  if (status.automatic)
    return "Practice timing is experimental. Check car identities after close passes.";
  return "Live times are provisional. Track the saved run for final results.";
}

export default function CameraBoard(props: Props) {
  const { status } = props;
  return (
    <>
      {status.automatic && <b>{policies[status.storage ?? "continuous"]}</b>}
      <BoardContents {...props} />
      <small>{timingNote(status)}</small>
    </>
  );
}
