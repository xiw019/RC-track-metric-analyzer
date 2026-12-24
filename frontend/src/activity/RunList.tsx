import { useEffect } from "react";
import {
  ArrowUp,
  ChevronRight,
  FileVideo,
  Plus,
  Timer,
  Trash2,
} from "lucide-react";
import { recordingName, timingView, type Run, type RunReview, type Source } from "./model";

type Props = {
  runs: Run[];
  readOnly: boolean;
  review: (run: Run, target: RunReview | "open") => void;
  move: (index: number) => void;
  edit: (run: Run) => void;
  trash: (run: Run) => void;
  linkVideo: (run: Run) => void;
  open: (id: string) => void;
};

const measuredTail = 24;

function sourceStatus(link: Source) {
  if (!link.available) return "Video unavailable";
  return link.tracked ? "Report ready" : "Setup needed";
}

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
  review,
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

  function canOpen(link: Source) {
    return link.available ? !readOnly : link.tracked;
  }

  function openSource(run: Run, link: Source) {
    if (link.available) open(link.id);
    else if (link.tracked) review(run, link);
  }

  function chooseSource(id: string) {
    const sources = document.getElementById(id);
    if (!(sources instanceof HTMLDetailsElement)) return;
    sources.open = true;
    const first = sources.querySelector<HTMLButtonElement>("button:enabled");
    first?.focus({ preventScroll: true });
    first?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }

  return (
    <>
      {runs.map((run, i) => {
        const single = run.sources.length === 1 ? run.sources[0] : undefined;
        const timing = timingView(run);
        const direct = timing ? undefined : single;
        const picker = !timing && run.sources.length > 1;
        const sourceId = "sources-" + run.id;
        const Icon = timing || direct?.tracked ? Timer : ChevronRight;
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
              <button
                className="actOpen"
                data-run-timing={timing ? "" : undefined}
                data-link-id={direct?.id}
                aria-controls={picker ? sourceId : undefined}
                disabled={!timing && !run.sources.some(canOpen)}
                onClick={() => {
                  if (timing) review(run, timing);
                  else if (direct) review(run, readOnly ? direct : "open");
                  else chooseSource(sourceId);
                }}
              >
                <Icon size={15} />
                Open run
              </button>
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
                id={sourceId}
                className="actAssets"
                open={!direct?.available}
              >
                <summary>
                  <span>Sources</span> {run.sources.length}
                  {single && (
                    <span className={single.available && single.tracked ? "actReady" : ""}>
                      {sourceStatus(single)}
                    </span>
                  )}
                  {direct?.tracked && !direct.available && <span>Saved report</span>}
                </summary>
                {picker && <p className="actHint">Choose a recording to set up.</p>}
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
                        {!single && <>{" · "}<span>{sourceStatus(link)}</span></>}
                      </small>
                    </div>
                    {!direct && (
                      <button
                        data-link-id={link.id}
                        disabled={!canOpen(link)}
                        onClick={() => openSource(run, link)}
                      >
                        {!link.tracked ? "Set up video" : link.available ? "Open report" : "Saved report"}
                      </button>
                    )}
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
