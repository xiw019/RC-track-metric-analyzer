import {
  ArrowUp,
  ChevronRight,
  FileVideo,
  Plus,
  Timer,
  Trash2,
} from "lucide-react";
import { recordingName, type Run, type Source } from "./model";

type Props = {
  runs: Run[];
  timing?: (run: Run) => void;
  move: (index: number) => void;
  edit: (run: Run) => void;
  trash: (run: Run) => void;
  linkVideo: (run: Run) => void;
  open: (id: string) => void;
};

export default function RunList({
  runs,
  timing,
  move,
  edit,
  trash,
  linkVideo,
  open,
}: Props) {
  function recordingButton(link: Source, showIcon = false) {
    const Icon = link.tracked ? Timer : ChevronRight;
    return (
      <button
        className="actOpen"
        data-link-id={link.id}
        disabled={!link.available}
        onClick={() => open(link.id)}
      >
        {showIcon && <Icon size={15} />}
        {link.tracked ? "Open report" : "Open run"}
      </button>
    );
  }

  return (
    <>
      {runs.map((run, i) => {
        const single = run.sources.length === 1 && run.sources[0];
        return (
          <section key={run.id} className="actRun" data-run-id={run.id}>
            <div className="actBar">
              <h3 tabIndex={-1}>
                <small>{String(i + 1).padStart(2, "0")}</small>{" "}
                <span translate="no">{run.name}</span>
              </h3>

              {i > 0 && (
                <button
                  aria-label="Move run up"
                  title="Move run up"
                  onClick={() => move(i)}
                >
                  <ArrowUp size={14} />
                </button>
              )}
              <button onClick={() => edit(run)}>Edit run</button>
              <button
                className="trashDelete"
                aria-label="Delete run"
                title="Delete run"
                onClick={() => trash(run)}
              >
                <Trash2 size={15} />
              </button>
              <button onClick={() => linkVideo(run)}>
                <Plus size={14} />
                Link video
              </button>
              {run.timing && timing && (
                <button
                  className="actOpen"
                  data-run-timing
                  onClick={() => timing(run)}
                >
                  <Timer size={15} />
                  Run data
                </button>
              )}
              {single && single.available && recordingButton(single, true)}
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
                open={!single || !single.available}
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
                    {!single && recordingButton(link)}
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
