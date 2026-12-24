import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import {
  reportConflict, requestConflict,
  type EditorReport, type EditorState, type ReportConflict, type SavedSetup,
} from "../library/recording";
import type { Job } from "../types";
import { checkedJob } from "./trackingJob";
import { trackingRequest, type TrackingAction } from "./trackingRequest";

type Handlers = {
  complete: (result: EditorReport) => void;
  failed: (message: string) => void;
  cancelled: () => void;
};

// A change of recording or job invalidates every outstanding response.
export function useTrackingJob(initial: EditorState, setup: SavedSetup, busy: boolean, handlers: Handlers) {
  const { source } = initial;
  const [job, setJob] = useState(initial.job);
  const [pendingReport, setPendingReport] = useState<"failed" | ReportConflict | null>(null);
  const id = job?.id;
  const callbacks = useRef(handlers);
  useEffect(() => {
    callbacks.current = handlers;
  }, [handlers]);

  async function submit(action: TrackingAction, selection: Parameters<typeof trackingRequest>[1],
                        confirm: (message: string) => boolean) {
    const { path, body, confirmation } = trackingRequest(action, selection);
    if (confirmation && !confirm(confirmation)) return;
    try {
      const submitted = await source.track(selection.result, setup, path, body);
      setJob(checkedJob(submitted, source.id));
    } catch (error) {
      const conflict = requestConflict(error);
      if (!conflict) throw error;
      setPendingReport(conflict);
    }
  }

  async function cancel() {
    if (id) await api("/jobs/" + id + "/cancel", { method: "POST" });
  }

  // Tracking is already committed. Retry only this read, even on a first run.
  async function loadCompleted(signal?: AbortSignal) {
    const data = await source.refresh(null, setup, signal);
    if (signal?.aborted) return;
    if (!data || typeof data === "string") {
      setPendingReport(data ?? "failed");
      return;
    }
    setPendingReport(null);
    callbacks.current.complete(data);
  }

  useEffect(() => {
    // A finish saved while tracking replaces the setup used for completion.
    // Abort older reads until the foreground task has accepted its new version.
    if (!id || busy) return;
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
          case "error": {
            const conflict = reportConflict(update.conflict);
            if (conflict) setPendingReport(conflict);
            else callbacks.current.failed(update.message);
            break;
          }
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
  }, [id, source, setup, busy]);
  return { job, submit, cancel, pendingReport, retryReport: loadCompleted };
}
