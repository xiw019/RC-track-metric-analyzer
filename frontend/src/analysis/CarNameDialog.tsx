import { useEffect, useRef, useState } from "react";
import { Check, Pencil } from "lucide-react";
import type { Car } from "../types";
import { carColor } from "../replay/paths";

export default function CarNameDialog({ car, saved, save, close }: {
  car: Car;
  saved: boolean;
  save: (name: string) => Promise<void>;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(car.name);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const name = draft.trim();
  const length = Array.from(name).length;
  const valid = length > 0 && length <= 40 && !/[\x00-\x1f\x7f]/.test(name);
  useEffect(() => {
    dialog.current?.showModal();
    dialog.current?.querySelector("input")?.select();
  }, []);
  return (
    <dialog className="guide name-editor car-name" aria-labelledby="rename-heading" ref={dialog}
      onCancel={e => { e.preventDefault(); if (!busy) close(); }}>
      <form onSubmit={async e => {
        e.preventDefault();
        if (!valid || busy) return;
        setBusy(true);
        try {
          if (name !== car.name) await save(name);
          close();
        } catch (err) {
          setError((err as Error).message);
          setBusy(false);
        }
      }}>
        <h2 id="rename-heading">
          <Pencil size={17} style={{ color: carColor(car.id) }} />
          Rename car
        </h2>
        <div>
          <div className="line">
            <label htmlFor="car-name">Car name</label>
            <small>{length} / 40</small>
          </div>
          <input id="car-name" autoComplete="off" value={draft} disabled={busy}
            placeholder="Driver, car number or nickname" aria-invalid={!valid}
            onChange={e => { setDraft(e.target.value); setError(""); }} />
        </div>
        {error || !valid ? (
          <p role="alert">{error || "Enter a name of 1 to 40 characters on one line."}</p>
        ) : (
          <p>{saved
            ? "This updates the saved name. Tracks and lap times stay the same."
            : "This name will be saved with the next analysis."}</p>
        )}
        <div className="line">
          <button type="button" className="text-btn" disabled={busy} onClick={close}>Cancel</button>
          <button type="submit" className="cta" disabled={!valid || busy}>
            <Check size={16} /> {busy ? "Saving…" : "Save name"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
