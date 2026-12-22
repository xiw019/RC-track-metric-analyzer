import { useEffect, useState } from "react";
import { api, ApiError } from "../api";
import type { Activity } from "../activity/model";
import type { Status, TimingIssue } from "./cameraState";
import { cameraRead } from "./cameraRead";

export type CameraProps = {
  session: Activity;
  rejoin: (id: string) => void;
  /** Interrupted stops release the camera without returning an updated Session. */
  done: (session?: Activity | "refresh") => void;
};

function timingIssue(
  status?: Status | null,
  stopped?: TimingIssue,
): TimingIssue | undefined {
  if (!status?.timing_failed) return stopped;
  if (status.timing_failure === "storage_full") return "storage_full";
  return stopped ?? "interrupted";
}

/** Keep the last Run available while reconciling a stop with the camera service. */
export function useCameraSession(
  { session, rejoin, done }: CameraProps,
  busy: boolean,
) {
  const [status, setStatus] = useState<Status | null>();
  const [retrying, setRetrying] = useState(false);
  const [outcome, setOutcome] = useState<Activity | "checking" | TimingIssue>();
  const checkingStop = outcome === "checking";
  const ended = !!outcome && !checkingStop;
  const failed = !!status?.timing_failed;
  const stopped =
    typeof outcome === "string" && !checkingStop ? outcome : undefined;
  const issue = timingIssue(status, stopped);

  // Rejoin only the active Session. Opening the picker never starts capture.
  const active = !!status;
  useEffect(() => {
    if (busy || ended) return;
    return cameraRead<Status | { state: "off" }>(
      "/live",
      (next) => {
        setRetrying(false);
        if (next.state === "off") {
          if (failed) setOutcome("interrupted");
          else if (checkingStop) setOutcome("unconfirmed");
          else setStatus(null);
          return;
        }
        if (checkingStop) setOutcome(undefined);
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
  }, [session.id, active, busy, rejoin, ended, failed, checkingStop]);

  async function finishCapture(save: boolean) {
    try {
      const result = await api<{ session: Activity }>("/live/stop", {
        method: "POST",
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
      if (status?.automatic) setOutcome("checking");
      throw e;
    }
  }

  return {
    status,
    setStatus,
    retrying,
    checkingStop,
    ended,
    finishCapture,
    issue,
    live: !outcome && !failed && status?.state === "live",
    back: () => done(typeof outcome === "string" ? "refresh" : outcome),
  };
}
