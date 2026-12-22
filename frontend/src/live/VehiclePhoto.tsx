import { useRef, useState } from "react";
import { CarFront, Trash2 } from "lucide-react";
import type { VehicleLibrary } from "./useVehicleLibrary";
import type { Stint } from "./vehicleChanges";

export function Photo({ src, saved }: { src?: string; saved?: boolean }) {
  const fallback = saved ? "Photo preview unavailable" : "No photo";
  const [failed, fail] = useState(false);
  return (
    <span className="carPhoto">
      {!src || failed ? (
        <>
          <CarFront size={23} />
          <small>{src ? fallback : "Photo deleted"}</small>
        </>
      ) : (
        <img
          alt=""
          draggable={false}
          loading="lazy"
          src={src}
          onError={() => fail(true)}
        />
      )}
    </span>
  );
}

function trainingStatus(row: Stint) {
  if (row.previous_shell) return "Previous shell";
  if (row.in_training) return "Currently used for training";
  if (row.confirmed) return "Confirmed, currently outside the training set";
  return "Not in training";
}

export function SelectedPhoto({
  library,
  runNames,
}: {
  library: VehicleLibrary;
  runNames: Record<string, string>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { chosen, entries, label, photo, deletePhoto, busy, error } = library;
  const row = chosen[0];
  if (chosen.length !== 1 || !row.reason || !row.has_photo || row.photo_deleted)
    return null;

  const details = (
    <div className="vlPhotoDetails">
      <Photo saved key={row.id} src={photo(row.id)} />
      <div>
        <b translate="no">{label(row.vehicle_id)}</b> ·{" "}
        <span translate="no">{runNames[row.run]}</span> · <span>Stint</span>{" "}
        {entries.indexOf(row) + 1}
        <small>
          <span>Stint start</span> {row.started.toFixed(2)} s ·{" "}
          <span>{trainingStatus(row)}</span>
        </small>
      </div>
    </div>
  );
  return (
    <div className="vlBar vlPhoto">
      {details}
      <button
        disabled={busy || !!error}
        onClick={() => dialog.current?.showModal()}
      >
        <Trash2 size={14} /> Delete saved photo…
      </button>
      <dialog
        key={row.id}
        ref={dialog}
        className="guide actTrash"
        aria-labelledby="deletePhotoTitle"
      >
        <h2 id="deletePhotoTitle">Permanently delete this photo?</h2>
        {details}
        <p>
          This removes the saved photo and its training label. Assignments, laps
          and original videos stay. You cannot undo this action.
        </p>
        <div className="actActions">
          <button onClick={() => dialog.current?.close()}>Cancel</button>
          <button
            className="trashMove"
            disabled={busy || !!error}
            onClick={() => {
              dialog.current?.close();
              void deletePhoto(row);
            }}
          >
            <Trash2 size={15} /> Delete permanently
          </button>
        </div>
      </dialog>
    </div>
  );
}
