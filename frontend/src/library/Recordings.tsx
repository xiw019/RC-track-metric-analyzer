import { useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronRight,
  FileVideo,
  Film,
  Folder,
  FolderInput,
  Search,
} from "lucide-react";
import { api } from "../api";
import Popup from "../Popup";
import type { Library, Video } from "../types";
import "./recordings.css";

type Recording = Library[number];
type Props = {
  library: Library;
  current?: Video;
  disabled: boolean;
  select: (id: string) => void;
  hasDraft: (id: string) => boolean;
  moved: (id: string, folder: string) => void;
};
const title = (v: Recording | Video) => v.name.replace(/^[a-f0-9]{8}_/, "");
const dateFormat = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", year: "numeric", hour: "numeric",
  minute: "2-digit", second: "2-digit", hour12: false,
});

function recordingTime(item: Recording) {
  return item.modified == null ? "" : dateFormat.format(item.modified * 1000);
}

function FolderDialog({
  item,
  library,
  moved,
  close,
}: Pick<Props, "library" | "moved"> & { item: Recording; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(item.folder ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const folders = new Set(library.map((entry) => entry.folder || ""));
  const name = draft.trim().toLowerCase() === "ungrouped" ? "" : draft.trim();
  const valid =
    Array.from(name).length <= 60 && !/[\x00-\x1f\x7f/\\]/.test(name);
  useEffect(() => {
    dialog.current?.showModal();
    dialog.current?.querySelector("input")?.select();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="guide name-editor recording-folder"
      aria-labelledby="folder-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) close();
      }}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          if (!valid || busy) return;
          setBusy(true);
          try {
            const saved = await api<{ id: string; folder: string }>(
              "/videos/" + item.id + "/folder",
              { method: "PUT", body: JSON.stringify({ name }) },
            );
            moved(saved.id, saved.folder);
            close();
          } catch (err) {
            setError((err as Error).message);
            setBusy(false);
          }
        }}
      >
        <div>
          <h2 id="folder-title">
            <FolderInput size={18} /> Organize recording
          </h2>
          <p translate="no">{title(item)}</p>
        </div>
        <label>
          Folder name
          <input
            value={draft}
            placeholder="Ungrouped"
            autoComplete="off"
            disabled={busy}
            aria-invalid={!valid}
            onChange={(e) => {
              setDraft(e.target.value);
              setError("");
            }}
          />
        </label>
        <div className="folder-options">
          {["", ...Array.from(folders).filter(Boolean)].map((label) => (
            <button
              type="button"
              key={label}
              disabled={busy}
              aria-pressed={name === label}
              onClick={() => {
                setDraft(label);
                setError("");
              }}
            >
              {label || "Ungrouped"}
            </button>
          ))}
        </div>
        {error || !valid ? (
          <p role="alert">
            {error || "Use up to 60 characters on one line without slashes."}
          </p>
        ) : (
          <p>
            Type a new name or choose a folder. The video and its analysis stay
            in place.
          </p>
        )}
        <div className="line">
          <button
            className="text-btn"
            type="button"
            onClick={close}
            disabled={busy}
          >
            Cancel
          </button>
          <button
            className="cta"
            type="submit"
            disabled={busy || !valid || name === (item.folder ?? "")}
          >
            <Check size={16} /> {busy ? "Saving…" : "Save folder"}
          </button>
        </div>
      </form>
    </dialog>
  );
}

function RecordingList({
  library,
  current,
  hasDraft,
  select,
  organize,
}: Pick<Props, "library" | "current" | "select" | "hasDraft"> & {
  organize: (item: Recording) => void;
}) {
  const [query, setQuery] = useState("");
  const search = query.trim().toLowerCase();
  const groups = new Map<string, Library>();
  const copies = new Map<string, number>();
  const stamp = (item: Recording) => title(item) + "/" + Math.floor(item.modified ?? 0);
  for (const item of library) {
    const key = stamp(item);
    copies.set(key, (copies.get(key) ?? 0) + 1);
    const folder = item.folder || "";
    if (
      search &&
      !title(item).toLowerCase().includes(search) &&
      !(folder || "Ungrouped").toLowerCase().includes(search)
    )
      continue;
    if (!groups.has(folder)) groups.set(folder, []);
    groups.get(folder)!.push(item);
  }
  return (
    <>
      <div className="menu-label">
        Local recordings <span>{library.length}</span>
      </div>
      <label className="recording-search">
        <Search size={15} />
        <input
          type="search"
          placeholder="Find a recording or folder"
          aria-label="Find a recording or folder"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </label>
      {groups.size === 0 && (
        <p className="menu-label" role="status">
          No matching recordings
        </p>
      )}
      {Array.from(groups, ([name, rows]) => (
        <details key={Number(!!search) + name} open>
          <summary>
            <ChevronRight size={14} />
            <Folder size={15} />
            <span translate={name ? "no" : "yes"}>{name || "Ungrouped"}</span>
            <small>{rows.length}</small>
          </summary>
          {rows.map((item) => (
            <div className="recording-row" key={item.id}>
              <button
                type="button"
                aria-current={current?.id === item.id}
                title={title(item)}
                onClick={() => select(item.id)}
              >
                {current?.id === item.id ? (
                  <Check size={16} />
                ) : (
                  <FileVideo size={16} />
                )}
                <span className="recording-info">
                  <span translate="no">{title(item)}</span>
                  <span className="recording-meta">
                    {[
                      item.tracked == null ? "" : item.tracked ? "Analyzed" : "Not analyzed",
                      recordingTime(item),
                      copies.get(stamp(item))! > 1 ? "#" + item.id.slice(0, 6) : "",
                    ].filter(Boolean).join(" · ")}
                  </span>
                </span>
                {hasDraft(item.id) ? (
                  <small className="recording-draft" title="Unfinished setup stays here until you close this session">Draft</small>
                ) : <small>{(item.size / 1048576).toFixed(1)} MB</small>}
              </button>
              <button
                type="button"
                className="organize"
                title="Organize recording"
                aria-label={"Organize " + title(item)}
                onClick={() => organize(item)}
              >
                <FolderInput size={16} />
              </button>
            </div>
          ))}
        </details>
      ))}
    </>
  );
}

export default function Recordings({
  library,
  current,
  hasDraft,
  disabled,
  select,
  moved,
}: Props) {
  const [editing, setEditing] = useState<Recording>();
  return (
    <>
      <Popup
        name="recordings"
        disabled={disabled || !library.length}
        label={
          <>
            <Film size={17} />
            <strong>{current ? title(current) : "Choose video"}</strong>
          </>
        }
      >
        <RecordingList
          library={library}
          hasDraft={hasDraft}
          current={current}
          select={select}
          organize={setEditing}
        />
      </Popup>
      {editing && (
        <FolderDialog
          item={editing}
          library={library}
          moved={moved}
          close={() => setEditing(undefined)}
        />
      )}
    </>
  );
}
