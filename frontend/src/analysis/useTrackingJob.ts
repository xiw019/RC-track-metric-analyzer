import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { EditorState } from "../library/recording";
import type { Job, Result } from "../types";
import { checkedJob } from "./trackingJob";
import { trackingRequest, type TrackingAction } from "./trackingRequest";

type Handlers = {
  complete: (result: Result) => void;
  failed: (message: string) => void;
  cancelled: () => void;
};

// A change of recording or job invalidates every outstanding response.
export function useTrackingJob(initial: EditorState, handlers: Handlers) {
  const { source } = initial;
  const [job, setJob] = useState(initial.job);
  const [pendingReport, setPendingReport] = useState(false);
  const id = job?.id;
  const callbacks = useRef(handlers);
  useEffect(() => {
    callbacks.current = handlers;
  }, [handlers]);

  async function submit(action: TrackingAction, setup: Parameters<typeof trackingRequest>[1],
                        confirm: (message: string) => boolean) {
    const { path, body, confirmation } = trackingRequest(action, setup);
    if (confirmation && !confirm(confirmation)) return;
    const submitted = await source.request<Job>(path, { method: "POST", body: JSON.stringify(body) });
    setJob(checkedJob(submitted, source.id));
  }

  async function cancel() {
    if (id) await api("/jobs/" + id + "/cancel", { method: "POST" });
  }

  // Tracking is already committed. Retry only this read, even on a first run.
  async function loadCompleted(signal?: AbortSignal) {
    const data = await source.report(signal).catch(() => null);
    if (signal?.aborted) return;
    setPendingReport(!data);
    if (data) callbacks.current.complete(data);
  }

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    const { signal } = controller;
    let timer = 0;
    async function poll() {
      try {
        const response = await api<Job>("/jobs/" + id, { signal });
        if (signal.aborted) return;
        const update = checkedJob(response, source.id, id);
        switch (update.status) {
          case "done":
            await loadCompleted(signal);
            break;
          case "error":
            callbacks.current.failed(update.message);
            break;
          case "cancelled":
            callbacks.current.cancelled();
            break;
          default:
            setJob(update);
            timer = window.setTimeout(poll, 550);
            return;
        }
      } catch (error) {
        if (signal.aborted) return;
        callbacks.current.failed((error as Error).message);
      }
      if (!signal.aborted) setJob(undefined);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, source]);
  return { job, submit, cancel, pendingReport, retryReport: loadCompleted };
}
