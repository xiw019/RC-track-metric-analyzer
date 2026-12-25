import { useEffect, useState } from "react";
import { useResource } from "../useResource";
import { readSession } from "./useActivityCatalogue";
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
  const { data: session, error, retry } = useResource(async (signal) => {
    if (sessionId) return readSession(sessionId, AbortSignal.any([signal, AbortSignal.timeout(10000)]));
  });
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

  if (retrying && showStatus && !error)
    return (
      <p role="status" className="actStatus">
        Camera service unavailable. Retrying…
      </p>
    );
  if (!sessionId) return null;
  if (error)
    return (
      <div className="banner warn" role="alert">
        <span>Could not load the live camera’s session.</span>
        <button onClick={retry}>Retry</button>
      </div>
    );
  return (
    <p className="actStatus" role="status">
      Loading the live camera’s session…
    </p>
  );
}
