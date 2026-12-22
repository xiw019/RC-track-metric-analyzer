import { useCaptureEscape } from "./useCaptureEscape";
import { useCallback, useEffect, useRef, useState } from "react";
import type { Status } from "./cameraState";
import TimingBoard from "./TimingBoard";
import LiveReview from "./LiveReview";

type View = "camera" | "board" | "history";

// Capture, status polling and end commands outlive each of these screens.
export function useCaptureView(
  status: Status | null | undefined,
  stale: boolean,
  stopped: boolean,
  busy: boolean,
) {
  const active = !!(status?.automatic && status.tracking && !stopped);
  const [view, setView] = useState<View>("camera");
  const previous = useRef<"camera" | "board">("camera");
  const boardButton = useRef<HTMLButtonElement>(null);
  const historyButton = useRef<HTMLButtonElement>(null);
  const board = view === "board";
  const history = view === "history";

  useEffect(() => {
    setView("camera");
  }, [active, status?.activity_id, status?.run_id]);

  const back = useCallback(() => {
    setView(history ? previous.current : "camera");
    (history ? historyButton : boardButton).current?.focus();
  }, [history]);

  useCaptureEscape(active && board ? back : undefined);

  if (!active || !status) return {};
  const returnLabel =
    previous.current === "board" ? "Back to timing board" : "Back to camera";
  const controls = (
    <>
      {!history && (
        <button
          ref={boardButton}
          aria-pressed={board}
          disabled={busy}
          onClick={() => setView(board ? "camera" : "board")}
        >
          {board ? "Back to camera" : "Timing board"}
        </button>
      )}
      <button
        ref={historyButton}
        aria-pressed={history}
        disabled={busy}
        onClick={() => {
          if (history) return back();
          previous.current = view;
          setView("history");
        }}
      >
        {history ? returnLabel : "Session laps"}
      </button>
    </>
  );
  if (history)
    return {
      controls,
      panel: (
        <LiveReview
          key={status.activity_id}
          session={status.activity_id}
          back={back}
        />
      ),
    };
  return {
    controls,
    panel: board ? <TimingBoard status={status} stale={stale} /> : null,
  };
}
