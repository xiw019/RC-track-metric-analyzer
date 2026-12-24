import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../../api";
import { cameraName, type ReplaySource } from "../../activity/model";
import RunWorkbench from "./RunWorkbench";
import SavedReport from "./SavedReport";
import { useRunWrite } from "./runWrite";

type Owner = { sessionId: string; runId: string; title: string };
type Measurement =
  | { kind: "live"; id: "live"; revision: string }
  | { kind: "recording"; id: string; revision: string };
type Results = {
  session_id: string;
  run_id: string;
  results: Measurement[];
  sources: ReplaySource[];
  adopted: string | null;
  has_choice: boolean;
  publication: "ready" | "pending" | "review" | "empty";
  version: number;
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
  const reading = useRef<AbortController | null>(null);
  const { saving, write } = useRunWrite();
  const [error, setError] = useState("");
  const picker = useRef<HTMLSelectElement>(null);
  const recovering = useRef(false);
  useLayoutEffect(() => {
    if (recovering.current && !error) picker.current?.focus();
    recovering.current = !!error;
  }, [error]);

  function accept(data: Results) {
    if (data.session_id !== sessionId || data.run_id !== runId)
      throw new Error("Run results changed. Refresh before choosing a result.");
    setIndex(data);
    setPreview((id) => data.results.some((r) => r.id === id) ? id : undefined);
    setError("");
  }

  function reload() {
    reading.current?.abort();
    reading.current = new AbortController();
    const { signal } = reading.current;
    api<Results>(url, { signal })
      .then((data) => { if (!signal.aborted) accept(data); })
      .catch((e) => { if (!signal.aborted) setError(e.message); });
  }
  useEffect(() => {
    reload();
    return () => reading.current?.abort();
  }, [url]);

  const selected = index?.results.find((r) => r.id === (preview ?? index.adopted));
  // The source view exposes this action only when its own pinned read succeeds.
  const pending = index?.publication === "pending" && selected?.id === index.adopted;
  const confirm = selected && selected.id !== index?.adopted && (
    <button className="cta" disabled={saving || readOnly || !!error} onClick={adopt}>Use this result</button>
  );
  async function adopt() {
    if (!selected || !index || readOnly || saving) return;
    try {
      await write(async () => {
        reading.current?.abort();
        const next = await api<Results>(url, {
          method: "PUT",
          body: JSON.stringify({ adopted: selected.id, version: index.version }),
        });
        accept(next);
      });
    } catch (err) {
      setError((err as Error).message);
    }
  }

  const warning = error && <div role="alert" className="banner warn">
    <span>{error}</span>
    <button autoFocus disabled={saving} onClick={reload}>Reload</button>
  </div>;
  if (!index) return (
    <div className="actBar">
      <button onClick={back}>Back to runs</button>
      {warning || <span role="status">Working…</span>}
    </div>
  );

  const { sources } = index;
  const cameras = new Map(sources.map((source, i) => [source.id, cameraName(source, i)]));
  const onlyLive = selected?.kind === "live" && index.adopted === "live" && index.results.length === 1;
  return <>
    {!onlyLive && <div className="actBar runResultChoice">
      {!!index.results.length && <label>
        <span>Timing source</span>
        <select ref={picker} value={selected?.id ?? ""} disabled={saving} onChange={(e) => setPreview(e.target.value)}>
          {!selected && <option value="" disabled>Choose a result</option>}
          {index.results.map((result) => (
            <option key={result.id} value={result.id} translate={result.kind === "live" ? "yes" : "no"}>
              {result.kind === "live" ? "Live timing" : cameras.get(result.id)}
            </option>
          ))}
        </select>
      </label>}
      {index.has_choice && !index.adopted && (
        <span role="status">The chosen result changed or is unavailable. This Run is excluded from totals.</span>
      )}
      {!selected ? <>
        <span role="status">{index.results.length
          ? "Review the timing source before using these results."
          : "Return to the Run list to check the recordings and analyze them again."}</span>
        <button autoFocus={!index.results.length} onClick={back}>Back to runs</button>
      </> : pending ? (
        <span role="status">Timing summary pending.</span>
      ) : selected.id === index.adopted ? (
        <strong role="status">Current Run result</strong>
      ) : <>
        <span role="status">Preview only. Lap times are not combined.</span>
      </>}
    </div>}
    {warning}
    {selected?.kind === "live" && (
      <RunWorkbench title={title} focusBack={onlyLive} source={{ kind: "timing", sessionId, runId }}
        sources={sources} back={back} confirm={confirm} readOnly={readOnly} />
    )}
    {selected?.kind === "recording" && (
      <SavedReport key={selected.id + "/" + selected.revision} source={{ ...owner, linkId: selected.id }}
        sources={sources}
        refresh={reload}
        onPublished={pending ? reload : undefined}
        revision={selected.revision} back={back} confirm={confirm} readOnly={readOnly} />
    )}
  </>;
}
