import { Plus, Undo2 } from "lucide-react";
import type { VehicleLibrary } from "./useVehicleLibrary";

type Props = { library: VehicleLibrary };

export function VehicleControls({ library }: Props) {
  const {
    edit,
    identities,
    groups,
    chosen,
    label,
    filter,
    filterBy,
    clear,
    undo,
    busy,
  } = library;
  return (
    <div className="vlBar">
      <select
        aria-label="Filter by car"
        value={filter}
        onChange={(e) => filterBy(e.target.value)}
      >
        <option value="">All cars</option>
        {identities
          .filter((c) => groups.has(c.id))
          .map((c) => (
            <option key={c.id} value={c.id} translate="no">
              {label(c.id)}
            </option>
          ))}
      </select>
      <span>
        {chosen.length} <span>selected</span> ·{" "}
        {chosen.reduce((n, e) => n + e.laps.length, 0)} <span>laps</span>
      </span>
      {!!chosen.length && <button onClick={clear}>Clear selection</button>}
      {undo && (
        <button disabled={busy} onClick={undo}>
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
        Photo pair counts timed out. You can still assign cars and confirm photos.
      </small>
    );
  return (
    <details className="vlPairs">
      <summary>Photo pairs in this session</summary>
      <div>
        <span>Same car</span> <b>{pairs.same_car}</b>
        <span>Different cars seen together</span> <b>{pairs.co_visible}</b>
      </div>
      Only confirmed training photos count. Different cars must appear at
      the same time in one run. The photos can come from different frames.
    </details>
  );
}

export function TrainingControls({ library }: Props) {
  const { identities, pairs, chosen, label, assign, feedback, busy } = library;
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
        <button disabled={busy} onClick={() => feedback(true)}>
          Confirm current identities
        </button>
      )}
      {chosen.some((e) => e.confirmed) && (
        <button disabled={busy} onClick={() => feedback(false)}>
          Remove from training
        </button>
      )}
      {suggestion && (
        <button disabled={busy} onClick={() => assign(chosen, suggestion)}>
          <span>Accept suggestion</span>{" "}
          <b translate="no">{label(suggestion)}</b>
        </button>
      )}
    </div>
  );
}

export function IdentityForm({ library }: Props) {
  const { busy, draft, edit, setDraft, saveIdentity } = library;
  if (!draft) return null;
  const close = () => edit();
  return (
    <form
      key={draft.car?.id ?? "new"}
      className="vlBar vlEdit"
      onSubmit={(e) => {
        e.preventDefault();
        void saveIdentity();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape" && !busy && !e.nativeEvent.isComposing) close();
      }}
    >
      <input
        autoFocus
        disabled={busy}
        maxLength={60}
        placeholder="Car name"
        aria-label="Car name"
        value={draft.name}
        onChange={(e) => setDraft({ ...draft, name: e.target.value })}
      />
      <label className="actCheck">
        <input
          type="checkbox"
          disabled={busy}
          checked={draft.crossSession}
          onChange={(e) =>
            setDraft({ ...draft, crossSession: e.target.checked })
          }
        />
        Use this car’s confirmed photos across sessions for local ReID
      </label>
      <small>
        When off, each session uses its own photos. You can still assign this
        car manually in other sessions on this device.
      </small>
      <button type="submit" disabled={busy || !draft.name.trim()}>
        Save identity
      </button>
      <button type="button" disabled={busy} onClick={close}>
        Cancel
      </button>
    </form>
  );
}
