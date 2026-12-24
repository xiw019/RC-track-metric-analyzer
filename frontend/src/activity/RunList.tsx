import { useEffect } from "react";
import {
  ArrowUp,
  ChevronRight,
  FileVideo,
  Plus,
  Timer,
  Trash2,
} from "lucide-react";
import { hasResultChoice, recordingName, type Run, type Source } from "./model";

type Props = {
  runs: Run[];
  readOnly: boolean;
  timing: (run: Run) => void;
  saved: (run: Run, link: Source) => void;
  move: (index: number) => void;
  edit: (run: Run) => void;
  trash: (run: Run) => void;
  linkVideo: (run: Run) => void;
  open: (id: string) => void;
};

const measuredTail = 24;

// A smooth End scroll can stop short as previously unseen Runs get measured.
// Start at the measured tail and let the browser finish its normal key action.
function jumpToTail(event: KeyboardEvent) {
  if (event.key !== "End" || event.defaultPrevented || event.shiftKey || event.altKey)
    return;
  const target = event.target;
  if (!(target instanceof Element)) return;
  if (target !== document.body && !target.closest("[data-run-id]")) return;
  document.querySelector(".actMain > [data-run-id]:last-child")
    ?.scrollIntoView({ block: "end", behavior: "instant" });
}

export default function RunList({
  runs,
  readOnly,
  timing,
  saved,
  move,
  edit,
  trash,
  linkVideo,
  open,
}: Props) {
  useEffect(() => {
    if (runs.length <= measuredTail) return;
    document.addEventListener("keydown", jumpToTail);
    return () => document.removeEventListener("keydown", jumpToTail);
  }, [runs.length]);

  function recordingButton(run: Run, link: Source, showIcon = false) {
    const offline = !link.available && link.tracked;
    const Icon = link.tracked ? Timer : ChevronRight;
    return (
      <button
        className="actOpen"
        data-link-id={link.id}
        disabled={!offline && (readOnly || !link.available)}
        onClick={() => offline ? saved(run, link) : open(link.id)}
      >
        {showIcon && <Icon size={15} />}
        {offline ? "Saved report" : link.tracked ? "Open report" : "Open run"}
      </button>
    );
  }

  return (
    <>
      {runs.map((run, i) => {
        const single = run.sources.length === 1 && run.sources[0];
        const choice = hasResultChoice(run);
        return (
          <section
            key={run.id}
            className="actRun"
            data-run-id={run.id}
            data-defer-layout={!run.notes && i < runs.length - measuredTail ? "" : undefined}
          >
            <div className="actBar">
              <h3 tabIndex={-1}>
                <small>{String(i + 1).padStart(2, "0")}</small>{" "}
                <span translate="no">{run.name}</span>
              </h3>

              {i > 0 && (
                <button
                  aria-label="Move run up"
                  title="Move run up"
                  disabled={readOnly}
                  onClick={() => move(i)}
                >
                  <ArrowUp size={14} />
                </button>
              )}
              <button disabled={readOnly} onClick={() => edit(run)}>
                Edit run
              </button>
              <button
                className="trashDelete"
                aria-label="Delete run"
                title="Delete run"
                disabled={readOnly}
                onClick={() => trash(run)}
              >
                <Trash2 size={15} />
              </button>
              <button disabled={readOnly} onClick={() => linkVideo(run)}>
                <Plus size={14} />
                Link video
              </button>
              {(run.timing || choice) && (
                <button
                  className="actOpen"
                  data-run-timing
                  onClick={() => timing(run)}
                >
                  <Timer size={15} />
                  Run data
                </button>
              )}
              {single && !choice && (single.available || single.tracked) && recordingButton(run, single, true)}
            </div>
            {run.notes && (
              <p className="actNotes" translate="no">
                {run.notes}
              </p>
            )}
            {!run.sources.length ? (
              !run.timing && <p>No sources yet</p>
            ) : (
              <details
                className="actAssets"
                open={choice || !single || !single.available}
              >
                <summary>
                  <span>Sources</span> {run.sources.length}
                  {single && (
                    <span
                      className={
                        single.available && single.tracked ? "actReady" : ""
                      }
                    >
                      {!single.available
                        ? "Video unavailable"
                        : single.tracked
                          ? "Report ready"
                          : "Setup needed"}
                    </span>
                  )}
                </summary>
                {run.sources.map((link) => (
                  <div className="actSource" key={link.id}>
                    <FileVideo size={16} />
                    <div>
                      <strong translate="no">{recordingName(link.name)}</strong>
                      <small>
                        {link.start_frame == null && link.end_frame == null ? (
                          <span>Full video</span>
                        ) : (
                          <>
                            <span>Linked range</span>{" "}
                            <span translate="no">
                              F{link.start_frame ?? 0} …{" "}
                              {link.end_frame == null ? "" : "F" + link.end_frame}
                            </span>
                          </>
                        )}
                        {!single && (
                          <>
                            {" · "}
                            <span>
                              {!link.available
                                ? "Video unavailable"
                                : link.tracked
                                  ? "Tracked"
                                  : "Setup needed"}
                            </span>
                          </>
                        )}
                      </small>
                    </div>
                    {(!single || choice) && recordingButton(run, link)}
                  </div>
                ))}
              </details>
            )}
          </section>
        );
      })}
    </>
  );
}
