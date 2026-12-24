import { seconds } from "../lapStats";
import { useRef, useState } from "react";
import { CarFront, Trash2 } from "lucide-react";
import type { VehicleLibrary } from "./useVehicleLibrary";
import type { Stint } from "./vehicleChanges";

export function Photo({ src, kind }: { src: string; kind: Stint["photo"] }) {
  const [failed, fail] = useState(false);
  const available = kind === "saved" || kind === "video";
  const fallback = kind === "deleted" ? "Photo deleted"
    : kind === "saved" ? "Photo preview unavailable" : "No photo";
  return (
    <span className="carPhoto">
      {!available || failed ? (
        <>
          <CarFront size={23} />
          <small>{fallback}</small>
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

function PhotoSource({ row }: { row: Stint }) {
  const source = row.photo_source;
  const segment = row.tracks.findIndex((t) => t.id === source?.track) + 1;
  const camera = source?.camera;
  return (
    <details className="vlSource">
      <summary>Photo source</summary>
      {!source && <small>Capture details were not recorded.</small>}
      <dl>
        {segment > 0 && (
          <>
            <dt>Track segment</dt>
            <dd>{segment}</dd>
          </>
        )}
        {source && (
          <>
            <dt>Camera</dt>
            <dd>
              {camera === "stream" ? "Video stream" : camera || "Unknown"}
            </dd>
            <dt>Descriptor at capture</dt>
            <dd translate="no">{source.descriptor_version}</dd>
          </>
        )}
        {row.label_source && (
          <>
            <dt>Label source</dt>
            <dd>
              {row.label_source === "assignment"
                ? "Manually assigned"
                : "Manually confirmed"}
            </dd>
          </>
        )}
        {row.training_descriptor && (
          <>
            <dt>Training descriptor</dt>
            <dd translate="no">{row.training_descriptor}</dd>
          </>
        )}
      </dl>
    </details>
  );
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
  if (chosen.length !== 1 || !row.reason || row.photo !== "saved")
    return null;

  const details = (
    <div className="vlPhotoDetails">
      <Photo kind={row.photo} src={photo(row.id)} />
      <div>
        <b translate="no">{label(row.vehicle_id)}</b> ·{" "}
        <span translate="no">{runNames[row.run]}</span> · <span>Stint</span>{" "}
        {entries.indexOf(row) + 1}
        <small>
          <span>{row.photo_source ? "Captured at" : "Stint start"}</span>{" "}
          {seconds(row.photo_source?.at ?? row.started)} s ·{" "}
          <span>{trainingStatus(row)}</span>
        </small>
      </div>
    </div>
  );
  return (
    <div key={row.id} className="vlBar vlPhoto">
      {details}
      <button
        disabled={busy || !!error}
        onClick={() => dialog.current?.showModal()}
      >
        <Trash2 size={14} /> Delete saved photo…
      </button>
      <PhotoSource row={row} />
      <dialog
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
