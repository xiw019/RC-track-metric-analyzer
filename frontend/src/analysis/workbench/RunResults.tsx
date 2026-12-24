import { useEffect, useState } from "react";
import { api } from "../../api";
import { recordingName } from "../../activity/model";
import RunWorkbench from "./RunWorkbench";
import SavedReport from "./SavedReport";

type Owner = { sessionId: string; runId: string; title: string };
type Measurement =
  | { kind: "live"; id: "live"; revision: string }
  | { kind: "recording"; id: string; name: string; revision: string };
type Results = {
  session_id: string;
  run_id: string;
  results: Measurement[];
  adopted: string | null;
  version: number;
  needs_review: boolean;
};

// Previewing another source never changes the Run's timing or adds its laps.
export default function RunResults({ owner, readOnly, back }: {
  owner: Owner;
  readOnly: boolean;
  back: () => void;
}) {
  const { sessionId, runId, title } = owner;
  const url = `/activities/${sessionId}/runs/${runId}/results`;
  const [index, setIndex] = useState<Results>();
  const [preview, setPreview] = useState<string>();
  const [attempt, retry] = useState(0);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  function accept(data: Results) {
    if (data.session_id !== sessionId || data.run_id !== runId)
      throw new Error("Run results changed. Refresh before choosing a result.");
    setIndex(data);
    setPreview(undefined);
  }

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<Results>(url, { signal })
      .then((data) => { if (!signal.aborted) accept(data); })
      .catch((e) => { if (!signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [url, attempt]);

  const selected = index?.results.find((r) => r.id === (preview ?? index.adopted));
  // The source view exposes this action only when its own pinned read succeeds.
  const confirm = selected && selected.id !== index?.adopted && (
    <button className="cta" disabled={saving || readOnly} onClick={adopt}>Use this result</button>
  );
  async function adopt() {
    if (!selected || !index || readOnly || saving) return;
    setSaving(true);
    try {
      accept(await api<Results>(url, {
        method: "PUT",
        body: JSON.stringify({ adopted: selected.id, version: index.version }),
      }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSaving(false);
    }
  }

  if (error || !index) return (
    <div className="actBar">
      <button onClick={back}>Back to runs</button>
      {error ? <>
        <span role="alert">{error}</span>
        <button onClick={() => { setError(""); setIndex(undefined); retry(attempt + 1); }}>Reload</button>
      </> : <span role="status">Working…</span>}
    </div>
  );

  return <>
    <div className="actBar runResultChoice">
      <label>
        <span>Timing source</span>
        <select value={selected?.id ?? ""} disabled={saving} onChange={(e) => setPreview(e.target.value)}>
          {!selected && <option value="" disabled>Choose a result</option>}
          {index.results.map((result, i) => (
            <option key={result.id} value={result.id} translate={result.kind === "live" ? "yes" : "no"}>
              {result.kind === "live" ? "Live timing" : `${i + 1} · ${recordingName(result.name)}`}
            </option>
          ))}
        </select>
      </label>
      {!selected ? <>
        <span role="status">{index.needs_review ? "Review the timing source before using these results." : "No measurements yet."}</span>
        <button onClick={back}>Back to runs</button>
      </> : selected.id === index.adopted ? (
        <strong role="status">Current Run result</strong>
      ) : <>
        <span role="status">Preview only. Lap times are not combined.</span>
      </>}
    </div>
    {selected?.kind === "live" && (
      <RunWorkbench title={title} source={{ kind: "timing", sessionId, runId }} back={back} confirm={confirm} />
    )}
    {selected?.kind === "recording" && (
      <SavedReport key={selected.revision} source={{ ...owner, linkId: selected.id }}
        revision={selected.revision} back={back} confirm={confirm} readOnly={readOnly} />
    )}
  </>;
}
