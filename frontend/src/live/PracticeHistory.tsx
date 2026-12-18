import { useEffect, useState } from "react";
import { api } from "../api";

type RecordItem = {
  id: string;
  run: string;
  vehicle: number;
  tracks: { id: string; method: string }[];
  review: boolean;
  reason: string | null;
  laps: { number: number; duration: number }[];
};

export default function PracticeHistory({
  session,
  runNames,
}: {
  session: string;
  runNames: Record<string, string>;
}) {
  const [entries, setEntries] = useState<RecordItem[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const path = "/practice/" + session;
  useEffect(() => {
    const controller = new AbortController();
    api<RecordItem[]>(path, { signal: controller.signal })
      .then((rows) => {
        if (!controller.signal.aborted) setEntries(rows);
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [path]);

  async function assign(entry: RecordItem, choice: string) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      setEntries(
        await api<RecordItem[]>(path + "/" + entry.id, {
          method: "PUT",
          body: JSON.stringify({
            previous: entry.vehicle,
            vehicle: Number(choice) || null,
          }),
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const vehicles = Array.from(new Set(entries.map((item) => item.vehicle)));
  return (
    <>
      {error && (
        <p role="alert" className="banner warn">
          {error}
        </p>
      )}
      {!!entries.length && (
        <details className="practiceHistory">
          <summary>
            <b>Practice history</b> · {entries.length} <span>Stints</span>
          </summary>
          <p className="actHint">
            Assign a completed stint to a car. Lap times stay unchanged.
          </p>
          {entries.map((entry, i) => (
            <details className="actAssets" key={entry.id}>
              <summary>
                <span translate="no">{runNames[entry.run]}</span> ·{" "}
                <span>Stint</span> {i + 1} · <span>Car</span> {entry.vehicle} ·{" "}
                {entry.laps.length} <span>laps</span>
                {["interrupted", "disconnected", "gap"].includes(
                  entry.reason ?? "",
                ) && <strong>Interrupted</strong>}
                {entry.review && <strong>Check identity</strong>}
              </summary>
              <div className="actBar">
                <label>
                  <span>Assign car</span>{" "}
                  <select
                    aria-label="Assign car"
                    disabled={busy || !entry.reason}
                    value={entry.vehicle}
                    onChange={(e) => void assign(entry, e.target.value)}
                  >
                    {vehicles.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                    <option value="0">New car identity</option>
                  </select>
                </label>
                {entry.review && (
                  <button
                    disabled={busy || !entry.reason}
                    onClick={() => void assign(entry, String(entry.vehicle))}
                  >
                    Confirm car
                  </button>
                )}
                {entry.tracks.length > 1 && (
                  <small>
                    <span>Joined tracks</span> · {entry.tracks.length}
                  </small>
                )}
                {entry.laps.map((lap) => (
                  <span key={lap.number}>
                    <small>{lap.number}</small>{" "}
                    <b>{lap.duration.toFixed(3)} s</b>
                  </span>
                ))}
              </div>
            </details>
          ))}
        </details>
      )}
    </>
  );
}
