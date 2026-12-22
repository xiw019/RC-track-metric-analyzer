import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import "./photoArchive.css";

type Archive = { count: number; limit: number | null; revision: number };
const path = "/live/photo-archive";

export default function PhotoArchive({ disabled }: { disabled: boolean }) {
  const [archive, setArchive] = useState<Archive | null>();
  const [attempt, reload] = useState(0);
  const [limited, setLimited] = useState(false);
  const [value, setValue] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(10000),
    ]);
    api<Archive>(path, { signal, cache: "no-store" })
      .then((data) => {
        if (!signal.aborted) setArchive(data);
      })
      .catch(() => {
        if (!controller.signal.aborted) setArchive(null);
      });
    function onFocus() {
      if (!dialog.current?.open) refresh();
    }
    window.addEventListener("focus", onFocus);
    return () => {
      controller.abort();
      window.removeEventListener("focus", onFocus);
    };
  }, [attempt]);

  function refresh() {
    setArchive(undefined);
    reload((n) => n + 1);
  }

  if (archive === null)
    return (
      <div className="photoArchive">
        <span role="status">Photo limit unavailable.</span>
        <button disabled={disabled} onClick={refresh}>
          Reload photo limit
        </button>
      </div>
    );
  if (!archive) return <small role="status">Loading photo limit…</small>;
  const { count, limit, revision } = archive;
  const full = limit !== null && count >= limit;
  const valid =
    !limited || (/^[0-9]+$/.test(value) && Number(value) <= 1000000);
  const next = limited ? Number(value) : null;

  async function save() {
    if (saving || error || !valid || next === limit) return;
    setSaving(true);
    try {
      const updated = await api<Archive>(path, {
        method: "PUT",
        body: JSON.stringify({ limit: next, revision }),
        signal: AbortSignal.timeout(15000),
      });
      setArchive(updated);
      dialog.current?.close();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="photoArchive">
      <button
        disabled={disabled}
        onClick={() => {
          setLimited(limit !== null);
          setValue(limit === null ? "" : String(limit));
          setError("");
          dialog.current?.showModal();
        }}
      >
        Car photo limit
      </button>
      <span role="status">
        <span>Saved photos</span> {count} ·{" "}
        {limit === null ? (
          <span>Unlimited</span>
        ) : (
          <>
            <span>Limit</span> {limit}
          </>
        )}
        {full && <strong>New car photos won’t be saved.</strong>}
      </span>
      <dialog
        ref={dialog}
        className="guide name-editor"
        aria-labelledby="archiveHeading"
        onCancel={(e) => {
          if (saving) e.preventDefault();
        }}
        onClose={() => {
          if (error) refresh();
        }}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          <h2 id="archiveHeading">Car photo limit</h2>
          <p>
            Counts your saved car photos across all sessions, including Trash.
            Existing photos stay. Timing and video are unaffected.
          </p>
          <label>
            <span>Archive setting</span>
            <select
              disabled={saving || !!error}
              value={limited ? "limited" : "unlimited"}
              onChange={(e) => setLimited(e.target.value === "limited")}
            >
              <option value="unlimited">Unlimited</option>
              <option value="limited">Set a limit</option>
            </select>
          </label>
          {limited && (
            <label>
              <span>Maximum saved photos</span>
              <input
                inputMode="numeric"
                disabled={saving || !!error}
                value={value}
                aria-invalid={!valid}
                aria-describedby="archiveHint"
                onChange={(e) => setValue(e.target.value)}
              />
            </label>
          )}
          <div id="archiveHint" role="status">
            <span>Saved photos</span> {count}
            {limited && (
              <small>
                Enter a whole number from 0 to 1,000,000. Zero pauses new
                photos.
              </small>
            )}
            {valid && next !== null && next <= count && (
              <strong>New car photos won’t be saved.</strong>
            )}
          </div>
          {error && <p role="alert">{error}</p>}
          <div className="line">
            <button
              type="button"
              disabled={saving}
              onClick={() => dialog.current?.close()}
            >
              {error ? "Reload photo limit" : "Cancel"}
            </button>
            {!error && (
              <button
                className="cta"
                type="submit"
                disabled={saving || !valid || next === limit}
              >
                {saving ? "Saving…" : "Save limit"}
              </button>
            )}
          </div>
        </form>
      </dialog>
    </div>
  );
}
