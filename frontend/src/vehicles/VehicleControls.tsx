import { Plus, Undo2 } from "lucide-react";
import { feedbackChanges, moves, undos } from "./library";
import { VehiclePicker } from "./VehicleOptions";
import type { VehicleLibrary } from "./useVehicleLibrary";

type Props = { library: VehicleLibrary };

export function VehicleControls({ library }: Props) {
  const {
    edit,
    identities,
    groups,
    chosen,
    filter,
    filterBy,
    clear,
    submit,
    busy,
  } = library;
  return (
    <div className="vlBar">
      {!!groups.size && (
        <>
          <VehiclePicker mode="filter" value={filter} select={filterBy}
            cars={identities.filter((car) => groups.has(car.id))} />
          <span>
            {chosen.length} <span>selected</span> ·{" "}
            {chosen.reduce((n, e) => n + e.laps.length, 0)} <span>laps</span>
          </span>
        </>
      )}
      {!!chosen.length && <button onClick={clear}>Clear selection</button>}
      {!!chosen.length && chosen.every((row) => row.can_undo) && (
        <button disabled={busy} onClick={() => submit(undos(chosen))}>
          <Undo2 size={14} />
          Undo assignment
        </button>
      )}
      <button className="vlAdd" disabled={busy} onClick={() => edit(null)}>
        <Plus size={15} />
        New identity
      </button>
    </div>
  );
}

function PhotoPairs({ pairs }: Pick<VehicleLibrary, "pairs">) {
  if (pairs === undefined) return null;
  if (pairs === null)
    return (
      <small>
        Photo pair counts timed out. You can still assign cars and confirm
        photos.
      </small>
    );
  return (
    <details className="vlPairs">
      <summary>Photo pairs in this session</summary>
      <div>
        <span>Same car</span> <b>{pairs.same_car}</b>
        <span>Different cars seen together</span> <b>{pairs.co_visible}</b>
      </div>
      Only confirmed training photos count. Different cars must appear at the
      same time in one run. The photos can come from different frames.
    </details>
  );
}

export function TrainingControls({ library }: Props) {
  const { identities, pairs, chosen, label, submit, busy } = library;
  const suggestion = chosen.length === 1 ? chosen[0].suggestion : undefined;
  return (
    <div className="vlBar vlLearn">
      <span>Local ReID</span>
      <span>
        {identities.reduce((n, c) => n + (c.examples ?? 0), 0)}{" "}
        <span>training photos in library</span>
      </span>
      <PhotoPairs pairs={pairs} />
      {identities.filter((c) => c.examples).length < 2 && (
        <small>Confirm photos of two different cars to get suggestions.</small>
      )}
      {chosen.some((e) => e.can_learn && !e.confirmed) && (
        <button disabled={busy} onClick={() => submit(feedbackChanges(chosen, true))}>
          Confirm current identities
        </button>
      )}
      {chosen.some((e) => e.confirmed) && (
        <button disabled={busy} onClick={() => submit(feedbackChanges(chosen, false))}>
          Remove from training
        </button>
      )}
      {suggestion && (
        <button disabled={busy} onClick={() => submit(moves(chosen, suggestion))}>
          <span>Accept suggestion</span>{" "}
          <b translate="no">{label(suggestion)}</b>
        </button>
      )}
    </div>
  );
}
