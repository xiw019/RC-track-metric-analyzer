import { useEffect, useState } from "react";
import { api } from "../api";
import type { Activity } from "./model";

type Props = {
  sessionId: string;
  onLoaded: (session: Activity) => void;
};

export default function CameraSessionRecovery({ sessionId, onLoaded }: Props) {
  const [attempt, retry] = useState(0);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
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
        onLoaded(session);
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, [sessionId, onLoaded, attempt]);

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
