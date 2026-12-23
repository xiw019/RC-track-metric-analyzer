import { useEffect, useRef } from "react";
import { api } from "../api";
import { fetchReport } from "../library/recording";
import type { Job, Result } from "../types";
import { checkedJob } from "./trackingJob";

type Handlers = {
  progress: (job?: Job) => void;
  complete: (result: Result) => void;
  failed: (message: string) => void;
  cancelled: () => void;
};

// A change of recording or job invalidates every outstanding response.
export function useTrackingJob(
  id: string | undefined,
  sourceId: string,
  handlers: Handlers,
) {
  const callbacks = useRef(handlers);
  useEffect(() => {
    callbacks.current = handlers;
  }, [handlers]);
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    const { signal } = controller;
    let timer = 0;
    async function poll() {
      try {
        const response = await api<Job>("/jobs/" + id, { signal });
        if (signal.aborted) return;
        const update = checkedJob(response, sourceId, id);
        switch (update.status) {
          case "done": {
            const data = await fetchReport(sourceId, signal);
            if (signal.aborted) return;
            callbacks.current.complete(data);
            break;
          }
          case "error":
            callbacks.current.failed(update.message);
            break;
          case "cancelled":
            callbacks.current.cancelled();
            break;
          default:
            callbacks.current.progress(update);
            timer = window.setTimeout(poll, 550);
            return;
        }
      } catch (error) {
        if (signal.aborted) return;
        callbacks.current.failed((error as Error).message);
      }
      callbacks.current.progress();
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, sourceId]);
}
