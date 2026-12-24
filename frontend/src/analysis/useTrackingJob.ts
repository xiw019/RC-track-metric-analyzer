import { useEffect, useEffectEvent, useState } from "react";
import { api, ApiError } from "../api";
import {
  reportConflict, requestConflict,
  type EditorState, type ReportConflict, type SavedSetup,
} from "../library/recording";
import type { Job } from "../types";
import { checkedJob, trackPending, type TrackingProgressJob } from "./trackingJob";
import { trackingRequest, type TrackingAction } from "./trackingRequest";

type Handlers = {
  complete: (receipt: Job, signal: AbortSignal) => Promise<void>;
  conflict: (issue: ReportConflict) => void;
  failed: (message: string) => void;
  cancelled: () => void;
};

function interrupted(error: unknown) {
  if (error instanceof TypeError) return true; // fetch rejected before a response
  if (!(error instanceof ApiError)) return false;
  const { status } = error.response;
  return status === 408 || status === 429 || status >= 500;
}

// A change of recording or job invalidates every outstanding response.
export function useTrackingJob(initial: EditorState, setup: SavedSetup, busy: boolean, handlers: Handlers) {
  const { source } = initial;
  const [job, setJob] = useState<TrackingProgressJob | undefined>(initial.job);
  const id = job?.id;
  const callbacks = useEffectEvent(() => handlers);

  async function submit(action: TrackingAction, selection: Parameters<typeof trackingRequest>[1],
                        confirm: (message: string) => boolean) {
    if (job || busy) return;
    const { path, body, confirmation } = trackingRequest(action, selection);
    if (confirmation && !confirm(confirmation)) return;
    try {
      const submitted = await source.track(selection.result, setup, path, body);
      const next = checkedJob(submitted, source.id);
      trackPending(source.key, next.id);
      setJob(next);
    } catch (error) {
      const conflict = requestConflict(error);
      if (!conflict) throw error;
      handlers.conflict(conflict);
    }
  }

  async function cancel() {
    if (!id) return;
    try {
      await api("/jobs/" + id + "/cancel", { method: "POST" });
      setJob((current) => current?.id === id && current.cancelUnconfirmed
        ? { ...current, cancelUnconfirmed: false } : current);
    } catch (error) {
      if (!interrupted(error)) throw error;
      // Poll after a lost acknowledgement. Never replay a write automatically.
      setJob((current) => current?.id === id ? { ...current, cancelUnconfirmed: true } : current);
    }
  }

  useEffect(() => {
    // A finish saved while tracking replaces the setup used for completion.
    // Abort older reads until the foreground task has accepted its new version.
    if (!id || busy) return;
    const activeId = id;
    trackPending(source.key, id);
    const controller = new AbortController();
    const { signal } = controller;
    let timer = 0;
    let delay = 1000;
    async function poll() {
      let update: Job;
      try {
        const response = await api<Job>("/jobs/" + id, { signal });
        if (signal.aborted) return;
        update = checkedJob(response, source.id, id);
      } catch (error) {
        if (signal.aborted) return;
        if (interrupted(error)) {
          setJob((current) => current && !current.reconnecting ? { ...current, reconnecting: true } : current);
          timer = window.setTimeout(poll, delay);
          delay = Math.min(delay * 2, 5000);
          return;
        }
        callbacks().failed((error as Error).message);
        trackPending(source.key, activeId, true);
        setJob(undefined);
        return;
      }
      switch (update.status) {
        case "done":
          await callbacks().complete(update, signal);
          break;
        case "error": {
          trackPending(source.key, update.id, true);
          const conflict = reportConflict(update.conflict);
          if (conflict) callbacks().conflict(conflict);
          else callbacks().failed(update.message);
          break;
        }
        case "cancelled":
          trackPending(source.key, update.id, true);
          callbacks().cancelled();
          break;
        default:
          setJob((current) => current?.cancelUnconfirmed ? { ...update, cancelUnconfirmed: true } : update);
          delay = 1000;
          timer = window.setTimeout(poll, 550);
          return;
      }
      if (!signal.aborted) setJob(undefined);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, source, setup, busy]);
  return { job, submit, cancel };
}
