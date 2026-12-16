import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Result, Video } from "../types";
import { recordingSession } from "../analysis/workbench/session";
import "./sessions.css";

const AnalysisDesk = lazy(() => import("../analysis/workbench/AnalysisDesk"));
type RecordInfo = {
  id: string;
  name: string;
  video_id: string;
  created: number;
  cars: number;
  laps: number;
  recording: string;
};
type Saved = {
  metadata: RecordInfo;
  available: boolean;
  result: Result & { video: Video };
};
type Props = { current?: Video; close: () => void; showActivities: () => void };

function SavedReview({ record, back }: { record: Saved; back: () => void }) {
  const { metadata: m, result: r, available } = record;
  const video = { ...r.video, name: m.name, id: m.video_id };
  if (available)
    return (
      <Suspense fallback={<p>Opening session…</p>}>
        <AnalysisDesk
          data={recordingSession(video, r)}
          library={[]}
          choose={back}
          exit={back}
          archived
        />
      </Suspense>
    );
  return (
    <section>
      <div className="shelfHead">
        <h2 translate="no">{m.name}</h2>
        <button className="cta" onClick={back}>
          Back to sessions
        </button>
      </div>
      <p>Saved session · Read only</p>
      <p>Source video unavailable. Saved measurements are still available.</p>
      {r.bird && <img src={r.bird.image} alt="Saved overhead view" />}
      {r.cars.map((c) => (
        <div className="shelfCar" key={c.id}>
          <strong translate="no">{c.name}</strong>　{c.laps.length} Laps　
          {(100 * c.stats.observed_fraction).toFixed(1)}%　
          <span>Observed</span>
          <p>
            {c.laps
              .map(
                (l) => "L" + l.lap_number + "　" + l.lap_time.toFixed(3) + " s",
              )
              .join("　 /　 ")}
          </p>
        </div>
      ))}
    </section>
  );
}

export default function SessionShelf({
  current,
  close,
  showActivities,
}: Props) {
  const modal = useRef<HTMLDialogElement>(null);
  const [rows, setRows] = useState<RecordInfo[]>([]);
  const [opened, setOpened] = useState<Saved>();
  const [title, setTitle] = useState(
    (current?.name ?? "")
      .replace(/^[a-f0-9]{8}_/i, "")
      .replace(/\.[^.]+$/, "")
      .slice(0, 80),
  );
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState("");
  useEffect(() => {
    const node = modal.current!;
    node.showModal();
    let alive = true;
    api<RecordInfo[]>("/sessions")
      .then((items) => {
        if (alive) setRows(items);
      })
      .catch((e) => {
        if (alive) setError(e.message);
      })
      .finally(() => {
        if (alive) setBusy(false);
      });
    return () => {
      alive = false;
      node.close();
    };
  }, []);
  async function run(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function save() {
    if (!current || !title.trim()) return;
    void run(async () => {
      const record = await api<RecordInfo>(
        "/videos/" + current.id + "/sessions",
        { method: "POST", body: JSON.stringify({ name: title.trim() }) },
      );
      setSaved(record.id);
      setRows((items) => [record, ...items]);
    });
  }
  return (
    <dialog
      className="shelf"
      ref={modal}
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) {
          if (opened) setOpened(undefined);
          else close();
        }
      }}
    >
      {opened ? (
        <SavedReview record={opened} back={() => setOpened(undefined)} />
      ) : (
        <>
          <div className="shelfHead">
            <h2>Saved sessions</h2>
            <button disabled={busy} onClick={close}>
              Close
            </button>
          </div>
          <button disabled={busy} onClick={showActivities}>
            Sessions and runs
          </button>
          {current && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                save();
              }}
            >
              <label htmlFor="sessionName">Session name</label>
              <input
                id="sessionName"
                maxLength={80}
                value={title}
                onChange={(e) => {
                  setTitle(e.target.value);
                  setSaved("");
                }}
              />
              <button
                className="cta"
                disabled={busy || !title.trim() || !!saved}
              >
                {saved ? "Saved" : "Save session"}
              </button>
            </form>
          )}
          <p>
            Each session keeps its own timing, tracks and calibration. Video
            playback uses the original recording.
          </p>
          {busy && <p role="status">Working…</p>}
          {error && (
            <p className="banner warn" role="alert">
              {error}
            </p>
          )}
          {!busy && !rows.length && !error && <p>No sessions saved yet.</p>}
          {rows.map((row) => (
            <button
              className="shelfItem"
              disabled={busy}
              key={row.id}
              onClick={() =>
                void run(async () =>
                  setOpened(await api<Saved>("/sessions/" + row.id)),
                )
              }
            >
              <span translate="no">
                <strong>{row.name}</strong>
                <small>{row.recording.replace(/^[a-f0-9]{8}_/i, "")}</small>
              </span>
              <span>
                {row.cars} <span>Cars</span>　{row.laps} Laps
              </span>
              <time>{new Date(row.created * 1000).toLocaleString()}</time>
              <span>Open</span>
            </button>
          ))}
        </>
      )}
    </dialog>
  );
}
