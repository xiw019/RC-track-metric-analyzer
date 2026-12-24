import { memo, useEffect, useRef, useState } from "react";
import { Play } from "lucide-react";
import { api } from "../api";
import { seconds } from "../lapStats";
import { lapVideoPath, SavedLap } from "./LapVideo";
import { useCaptureEscape } from "./useCaptureEscape";
import "./liveReview.css";

type Lap = {
  cursor: number;
  run: string;
  run_name: string;
  stint: string;
  started: number;
  vehicle: number;
  name: string | null;
  number: number;
  duration: number;
};
type Page = { laps: Lap[]; more: boolean };
type Request = { before?: number; newer: number[] };
const latest = (): Request => ({ newer: [] });

function useLapPages(session: string) {
  const [request, load] = useState<Request>(latest);
  const [page, show] = useState<Page & Request>();
  const [state, setState] = useState<"loading" | "ready" | "failed">("loading");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const query = request.before ? "?before=" + request.before : "";
    setState("loading");
    void api<Page>("/practice/" + session + "/laps" + query, {
      signal,
      cache: "no-store",
    }).then(
      (result) => {
        if (signal.aborted) return;
        show({ ...result, ...request });
        setState("ready");
      },
      () => {
        if (!signal.aborted) setState("failed");
      },
    );
    return () => controller.abort();
  }, [request, session]);

  function older() {
    if (!page?.laps.length) return;
    // Pin the first row so newly committed laps cannot shift a return visit.
    load({
      before: page.laps.at(-1)!.cursor,
      newer: [...page.newer, page.laps[0].cursor + 1],
    });
  }
  function newer() {
    if (page)
      load({ before: page.newer.at(-1), newer: page.newer.slice(0, -1) });
  }
  return {
    page,
    state,
    older,
    newer,
    refresh: () => load(latest()),
    retry: () => load({ ...request }),
  };
}

function LapLabel({ lap }: { lap: Lap }) {
  return (
    <>
      <span translate="no">{lap.run_name}</span>
      <b>
        #{lap.vehicle} <span translate="no">{lap.name}</span>
      </b>
      <span>
        <span>Stint start</span> {lap.started.toFixed(1)} s
      </span>
      <span>
        <span>Lap</span> {lap.number} · <b>{seconds(lap.duration)} s</b>
      </span>
    </>
  );
}

type Props = { session: string; back: () => void };

export default memo(function LiveReview({ session, back }: Props) {
  const { page, state, older, newer, refresh, retry } = useLapPages(session);
  const [selected, select] = useState<Lap>();
  const trigger = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (selected) closeButton.current?.focus();
  }, [selected]);
  function close() {
    select(undefined);
    trigger.current?.focus();
  }
  useCaptureEscape(selected ? close : back);
  const loading = state === "loading";
  function navigate(go: () => void) {
    select(undefined);
    go();
  }

  return (
    <section className="liveReview" aria-label="Session laps">
      <div className="vlBar">
        <strong>Session laps</strong>
        <small>Read only</small>
        <button onClick={() => navigate(refresh)}>Latest laps</button>
        <button
          disabled={loading || !page?.newer.length}
          onClick={() => navigate(newer)}
        >
          Newer laps
        </button>
        <button
          disabled={loading || !page?.more}
          onClick={() => navigate(older)}
        >
          Older laps
        </button>
      </div>
      {loading && <p role="status">Loading laps…</p>}
      {state === "failed" && (
        <p className="vlBar">
          <span role="alert">Could not load laps.</span>
          <button onClick={() => navigate(retry)}>Retry</button>
        </p>
      )}
      {page && !page.laps.length && <p role="status">No completed laps</p>}
      {!!page?.laps.length && (
        <div className="reviewGrid">
          <div className="reviewLaps" key={page.laps[0].cursor}>
            {page.laps.map((lap) => (
              <button
                key={lap.cursor}
                disabled={loading}
                aria-pressed={lap === selected}
                onClick={(e) => {
                  trigger.current = e.currentTarget;
                  select(lap);
                }}
              >
                <Play size={15} aria-hidden />
                <LapLabel lap={lap} />
              </button>
            ))}
          </div>
          {selected ? (
            <section className="lapVideo">
              <header>
                <div className="vlBar">
                  <LapLabel lap={selected} />
                </div>
                <button ref={closeButton} onClick={close}>
                  Close video
                </button>
              </header>
              <SavedLap
                path={lapVideoPath(
                  session,
                  selected.run,
                  selected.stint,
                  selected.number,
                )}
              />
            </section>
          ) : (
            <p>Choose a lap to review its video. Times are in seconds.</p>
          )}
        </div>
      )}
    </section>
  );
});
