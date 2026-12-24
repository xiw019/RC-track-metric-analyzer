import { useEffect, useRef } from "react";
import { RotateCcw, Trash2, X } from "lucide-react";
import type { Activity, Run } from "./model";

export type TrashEntry = {
  id: string;
  session_id: string;
  session_name: string;
  date: string;
  run_name: string | null;
  run_count: number;
  removed: string;
};

export type TrashPanel =
  | { kind: "confirm"; session: Activity; run?: Run }
  | { kind: "list"; entries: TrashEntry[] };

type Props = {
  panel: TrashPanel;
  sessions: Pick<Activity, "id" | "date" | "name">[];
  close: () => void;
  move: (session: Activity, run?: Run) => void;
  restore: (id: string) => void;
};

export default function ActivityTrash({
  panel,
  sessions,
  close,
  move,
  restore,
}: Props) {
  const modal = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = modal.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  const title =
    panel.kind === "list"
      ? "Trash"
      : panel.run
        ? "Delete run?"
        : "Delete session?";
  return (
    <dialog
      ref={modal}
      className="guide actTrash"
      aria-labelledby="trashTitle"
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
    >
      <div className="actBar">
        <h2 id="trashTitle">{title}</h2>
        {panel.kind === "list" && (
          <button aria-label="Close" onClick={close}>
            <X size={16} />
          </button>
        )}
      </div>
      {panel.kind === "confirm" ? (
        <>
          <div className="trashTarget">
            <strong translate="no">
              {panel.run?.name ?? panel.session.name}
            </strong>
            <small>
              {panel.run && <span translate="no">{panel.session.name} · </span>}
              <time>{panel.session.date}</time> ·{" "}
              <span>{panel.run ? "Sources" : "Runs"}</span>{" "}
              {panel.run ? panel.run.sources.length : panel.session.runs.length}
            </small>
          </div>
          <p>
            {panel.run
              ? "You can restore this run and its analysis from Trash. Original videos stay in your library."
              : "All runs in this session will move to Trash together. You can restore them later. Original videos stay in your library."}
          </p>
          <div className="actActions">
            <button onClick={close}>Cancel</button>
            <button
              className="trashMove"
              onClick={() => move(panel.session, panel.run)}
            >
              <Trash2 size={15} /> Move to Trash
            </button>
          </div>
        </>
      ) : !panel.entries.length ? (
        <p>Trash is empty.</p>
      ) : (
        <ul>
          {panel.entries.map((entry) => {
            const parent = sessions.find(
              (item) => item.id === entry.session_id,
            );
            const blocked = entry.run_name !== null && !parent;
            return (
              <li className="actBar" key={entry.id}>
                <div>
                  <small>
                    <span>{entry.run_name ? "Run" : "Session"}</span> ·{" "}
                    <time>{parent?.date ?? entry.date}</time>
                  </small>
                  <strong translate="no">
                    {entry.run_name ?? entry.session_name}
                  </strong>
                  {entry.run_name ? (
                    <small translate="no">
                      {parent?.name ?? entry.session_name}
                    </small>
                  ) : (
                    <small>
                      <span>Runs</span> {entry.run_count}
                    </small>
                  )}
                  <small>
                    <span>Deleted</span>{" "}
                    <time>
                      {new Date(
                        entry.removed.replace(" ", "T") + "Z",
                      ).toLocaleString()}
                    </time>
                  </small>
                  {blocked && <small>Restore the session first.</small>}
                </div>
                <button disabled={blocked} onClick={() => restore(entry.id)}>
                  <RotateCcw size={14} /> Restore
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </dialog>
  );
}
