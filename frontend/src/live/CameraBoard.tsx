import {
  colors,
  emptyBoard,
  pickCar,
  policies,
  seconds,
  type Status,
  type CarPick,
  type LiveCar,
} from "./cameraState";

type Props = {
  status: Status;
  picks: CarPick[];
  setPicks: (picks: CarPick[]) => void;
};

function ManualPicks({ status, picks, setPicks }: Props) {
  const roster = status.roster ?? [];
  function replace(i: number, next: CarPick) {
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

function CarTimes({ car, color }: { car: LiveCar; color: string }) {
  return (
    <article>
      <h3>
        <i style={{ background: color }} />
        <span translate="no">{car.name}</span>
        <small>
          <span>{car.count ?? car.laps.length}</span> laps
        </small>
      </h3>
      {car.review && <small className="liveWarn">Check identity</small>}
      <strong className="liveLast">{seconds(car.laps.at(-1)?.time)}</strong>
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

function timingNote(status: Status) {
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
