import type { KeyboardEvent } from "react";
import { vehicleNameInput } from "../VehicleOptions";
import type { VehicleLibrary } from "./useVehicleLibrary";

export default function IdentityForm({ library }: { library: VehicleLibrary }) {
  const { busy, draft, current, edit, setDraft, saveIdentity } = library;
  if (!draft) return null;
  const close = () => edit();
  function escape(e: KeyboardEvent) {
    if (e.key === "Escape" && !busy && !e.nativeEvent.isComposing) close();
  }
  const { car } = draft;
  if (car && (!current || car.name !== current.name || car.cross_session !== current.cross_session ||
      car.shell_revision !== current.shell_revision)) {
    const proposed = draft.name !== car.name ? draft.name : undefined;
    return <div className="vlBar" role="alert" onKeyDown={escape}>
      <span>Vehicle details changed. Review the latest settings before saving.</span>
      {current && <b translate="no">{library.label(current.id)}</b>}
      {proposed && <span><span>Unsaved name</span> · <b translate="no">{proposed}</b></span>}
      {current && <button autoFocus disabled={busy} onClick={() => edit(current, proposed)}>Review edit</button>}
      <button autoFocus={!current} disabled={busy} onClick={close}>Cancel</button>
    </div>;
  }
  const disabled = busy || !draft.name.trim();
  return (
    <form
      key={draft.car?.id ?? "new"}
      className="vlBar vlEdit"
      onSubmit={(e) => {
        e.preventDefault();
        // Enter in the name field must never confirm a shell change.
        if (!draft.newShell) void saveIdentity();
      }}
      onKeyDown={escape}
    >
      <input
        autoFocus
        disabled={busy}
        {...vehicleNameInput}
        value={draft.name}
        onChange={(e) => setDraft({ ...draft, name: e.target.value })}
      />
      <label className="actCheck">
        <input
          type="checkbox"
          disabled={busy}
          name="cross_session"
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
      {draft.car?.shell_revision && (
        <label className="actCheck">
          <input
            type="checkbox"
            name="new_shell"
            checked={draft.newShell}
            disabled={busy}
            onChange={(e) => setDraft({ ...draft, newShell: e.target.checked })}
          />
          This car has a new body shell
        </label>
      )}
      {draft.newShell && draft.car?.shell_revision ? (
        <>
          <small role="status">
            <b translate="no">{library.label(draft.car.id)}</b> ·{" "}
            <span>Body shell</span> {draft.car.shell_revision} →{" "}
            {draft.car.shell_revision + 1}
            <br />
            Starting with the next stint in any session, only new observations
            can identify this car. Earlier photos, laps and assignments stay.
            You cannot undo a shell change.
          </small>
          {!draft.name.trim() && <small>Name this car first.</small>}
          <button type="button" disabled={disabled} onClick={saveIdentity}>
            Confirm shell change
          </button>
        </>
      ) : (
        <button type="submit" disabled={disabled}>
          Save identity
        </button>
      )}
      <button type="button" disabled={busy} onClick={close}>
        Cancel
      </button>
    </form>
  );
}
