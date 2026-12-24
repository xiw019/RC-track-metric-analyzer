import { useEffect, useState } from "react";
import { api, ApiError } from "../api";
import type { Activity } from "../activity/model";
import type { Status, TimingIssue } from "./cameraState";
import { cameraRead } from "./cameraRead";

export type CameraProps = {
  session: Activity;
  rejoin: (id: string) => void;
  /** Interrupted stops release the camera without returning an updated Session. */
  done: (session?: Activity | "refresh", runId?: string) => void;
};

function timingIssue(
  status?: Status | null,
  stopped?: TimingIssue,
): TimingIssue | undefined {
  if (!status?.timing_failed) return stopped;
  if (status.timing_failure === "storage_full") return "storage_full";
  return stopped ?? "interrupted";
}

type Outcome = Activity | TimingIssue | "checking-record" | "checking-stop";

/** Reconcile uncertain commands with a read before offering another action. */
export function useCameraSession(
  { session, rejoin, done }: CameraProps,
  busy: boolean,
) {
  const [status, setStatus] = useState<Status | null>();
  // Commands belong to the camera shown when the driver clicked.
  const headers = status ? { "X-RC-Capture": status.capture_id } : undefined;
  const [retrying, setRetrying] = useState(false);
  const [outcome, setOutcome] = useState<Outcome>();
  const checking = outcome === "checking-stop" || outcome === "checking-record";
  const ended = !!outcome && !checking;
  const failed = !!status?.timing_failed;
  const stopped =
    typeof outcome === "string" && !checking ? outcome : undefined;
  const issue = timingIssue(status, stopped);

  // Rejoin only the active Session. Opening the picker never starts capture.
  const active = !!status;
  useEffect(() => {
    if (busy || ended) return;
    return cameraRead<Status | { state: "off" }>(
      "/live",
      (next) => {
        setRetrying(false);
        if (checking) setOutcome(undefined);
        if (next.state === "off") {
          if (failed) setOutcome("interrupted");
          else if (outcome === "checking-stop") setOutcome("unconfirmed");
          else setStatus(null);
          return;
        }
        if (next.activity_id !== session.id) {
          setStatus(undefined);
          rejoin(next.activity_id);
          return;
        }
        setStatus(next);
        return active;
      },
      () => setRetrying(true),
    );
  }, [session.id, active, busy, rejoin, ended, failed, outcome]);

  async function record(previewId: string) {
    try {
      const next = await api<Status>("/live/record", {
        method: "POST",
        headers,
        body: JSON.stringify({ preview_id: previewId }),
      });
      setStatus(next);
    } catch (error) {
      // The camera may already be recording. Even Close would discard it.
      setOutcome("checking-record");
      throw error;
    }
  }

  async function finishCapture(save: boolean) {
    try {
      const result = await api<{ session: Activity }>("/live/stop", {
        method: "POST",
        headers,
        body: JSON.stringify({ save }),
      });
      if (status?.run_id) setOutcome(result.session);
      else done(result.session);
    } catch (e) {
      if (
        e instanceof ApiError &&
        e.response.status === 503 &&
        e.response.headers.get("X-Timing-Failed") === "1"
      ) {
        const reason = e.response.headers.get("X-Timing-Failure");
        setOutcome(reason === "storage_full" ? reason : "interrupted");
        return;
      }
      // Reconcile a lost response with a read before offering another stop.
      setOutcome("checking-stop");
      throw e;
    }
  }

  return {
    status,
    setStatus,
    headers,
    retrying,
    checking,
    record,
    ended,
    finishCapture,
    issue,
    live: !outcome && !failed && status?.state === "live",
    back: () => done(typeof outcome === "string" ? "refresh" : outcome, status?.run_id),
  };
}
