import { useEffect, useState } from "react";
import { api } from "../api";
import { cameraRead } from "../live/cameraRead";
import type { Activity } from "./model";

type Props = {
  sessionId?: string;
  showStatus: boolean;
  rejoin: (id?: string) => void;
  onLoaded: (session: Activity) => void;
};

export default function CameraSessionRecovery({
  sessionId,
  showStatus,
  rejoin,
  onLoaded,
}: Props) {
  const [attempt, retry] = useState(0);
  const [failed, setFailed] = useState(false);
  const [session, setSession] = useState<Activity>();
  const [retrying, setRetrying] = useState(false);

  // Discover immediately. While the Session is missing, only watch for a
  // stop or switch. Confirm ownership again as soon as its details arrive.
  useEffect(() => {
    return cameraRead<{ activity_id?: string }>(
      "/live",
      ({ activity_id }) => {
        setRetrying(false);
        if (!activity_id && !sessionId) return;
        if (activity_id !== sessionId) return rejoin(activity_id);
        if (session) return onLoaded(session);
        return true;
      },
      () => setRetrying(true),
      sessionId && !session ? 1000 : undefined,
    );
  }, [sessionId, session, rejoin, onLoaded]);

  useEffect(() => {
    if (!sessionId) return;
    const controller = new AbortController();
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(10000),
    ]);
    setFailed(false);
    api<Activity>("/activities/" + encodeURIComponent(sessionId), {
      signal,
      cache: "no-store",
    })
      .then((session) => {
        if (signal.aborted) return;
        if (session?.id !== sessionId || !Array.isArray(session.runs))
          return setFailed(true);
        setSession(session);
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, [sessionId, attempt]);

  if (retrying && showStatus && !failed)
    return (
      <p role="status" className="actStatus">
        Camera service unavailable. Retrying…
      </p>
    );
  if (!sessionId) return null;
  if (failed)
    return (
      <div className="banner warn" role="alert">
        <span>Could not load the live camera’s session.</span>
        <button onClick={() => retry((n) => n + 1)}>Retry</button>
      </div>
    );
  return (
    <p className="actStatus" role="status">
      Loading the live camera’s session…
    </p>
  );
}
