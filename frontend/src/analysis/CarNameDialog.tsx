import { useEffect, useState } from "react";
import { Check, Pencil } from "lucide-react";
import { useSaveDialog } from "../useSaveDialog";
import type { Car } from "../types";
import { carColor } from "../replay/paths";

export default function CarNameDialog({ car, save, close }: {
  car: Car;
  save: (name: string) => Promise<void>;
  close: () => void;
}) {
  const { dialog, saving: busy, error, setError, save: submit } = useSaveDialog(close);
  const [draft, setDraft] = useState(car.name);
  const name = draft.trim();
  const length = Array.from(name).length;
  const valid = length > 0 && length <= 40 && !/[\x00-\x1f\x7f]/.test(name);
  useEffect(() => {
    dialog.current?.querySelector("input")?.select();
  }, [dialog]);
  return (
    <dialog className="guide name-editor car-name" aria-labelledby="rename-heading" ref={dialog}
      onCancel={e => { e.preventDefault(); if (!busy) close(); }}>
      <form onSubmit={e => {
        e.preventDefault();
        if (!valid || busy) return;
        if (name === car.name) close();
        else void submit(save, name);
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
          <p>This name applies only to this recording in this Run. The vehicle library, tracks and lap times stay the same.</p>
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
