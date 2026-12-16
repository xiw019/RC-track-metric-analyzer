import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import { Upload } from "lucide-react";
import { api } from "../api";
import type { VideoAsset } from "../types";
import {
  localDate,
  rangeInput,
  recordingName,
  revisions,
  sessionKinds,
  type RaceEvent,
  type Track,
  type Run,
  type Activity,
} from "./model";

type Action = (job: () => Promise<void>) => void;

function input(form: FormData, name: string) {
  return String(form.get(name) ?? "").trim();
}

function Form({
  title,
  submit,
  close,
  save,
  children,
  disabled,
}: {
  title: string;
  submit: string;
  close: () => void;
  save: (data: FormData) => void;
  children: ReactNode;
  disabled?: boolean;
}) {
  return (
    <form
      className="actEdit"
      onSubmit={(e: FormEvent<HTMLFormElement>) => {
        e.preventDefault();
        save(new FormData(e.currentTarget));
      }}
    >
      <h2>{title}</h2>
      {children}
      <div className="actActions">
        <button type="button" onClick={close}>
          Cancel
        </button>
        <button className="cta" disabled={disabled}>
          {submit}
        </button>
      </div>
    </form>
  );
}

type Props = { close: () => void; save: (data: object) => void; act: Action };

export function SessionForm({
  current,
  close,
  save,
  tracks,
  events,
  addEvent,
  act,
}: Props & {
  current?: Activity;
  tracks: Track[];
  events: RaceEvent[];
  addEvent: (event: RaceEvent) => void;
}) {
  const [eventId, setEventId] = useState(current?.event_id ?? "");
  const [eventName, setEventName] = useState("");
  const [revision, setRevision] = useState(current?.track_revision_id ?? "");
  const [trackName, setTrackName] = useState(current?.track_name ?? "");
  const maps = revisions(tracks);
  return (
    <Form
      title={current ? "Edit session" : "New session"}
      close={close}
      submit={current ? "Save changes" : "Create session"}
      disabled={eventId === "new"}
      save={(form) =>
        save({
          name: input(form, "name"),
          date: input(form, "date"),
          kind: input(form, "kind"),
          notes: input(form, "notes"),
          event_id: eventId || null,
          track_name: trackName.trim(),
          track_revision_id: revision || null,
        })
      }
    >
      <label>
        Session name
        <input
          autoFocus
          name="name"
          required
          maxLength={80}
          pattern=".*\S.*"
          defaultValue={current?.name}
        />
      </label>
      <div className="actFields">
        <label>
          Date
          <input
            type="date"
            name="date"
            required
            defaultValue={current?.date ?? localDate()}
          />
        </label>
        <label>
          Session type
          <select name="kind" defaultValue={current?.kind ?? "practice"}>
            {Object.entries(sessionKinds).map(([key, value]) => (
              <option key={key} value={key}>
                {value}
              </option>
            ))}
          </select>
        </label>
      </div>
      <label>
        Event
        <select value={eventId} onChange={(e) => setEventId(e.target.value)}>
          <option value="">No event</option>
          {events.map((event) => (
            <option key={event.id} value={event.id} translate="no">
              {event.name}
            </option>
          ))}
          <option value="new">New event</option>
        </select>
      </label>
      {eventId === "new" && (
        <div className="actBar">
          <label>
            Event name
            <input
              maxLength={80}
              value={eventName}
              onChange={(e) => setEventName(e.target.value)}
            />
          </label>
          <button
            type="button"
            disabled={!eventName.trim()}
            onClick={() =>
              act(async () => {
                const event = await api<RaceEvent>("/events", {
                  method: "POST",
                  body: JSON.stringify({ name: eventName.trim() }),
                });
                addEvent(event);
                setEventId(event.id);
                setEventName("");
              })
            }
          >
            Create event
          </button>
        </div>
      )}
      <div className="actFields">
        <label>
          Track name
          <input
            value={trackName}
            onChange={(e) => {
              setTrackName(e.target.value);
              setRevision("");
            }}
            maxLength={80}
          />
        </label>
        <label>
          Track map
          <select
            value={revision}
            onChange={(e) => {
              const selected = maps.find((map) => map.id === e.target.value);
              setRevision(e.target.value);
              if (selected) setTrackName(selected.track);
            }}
          >
            <option value="">No map</option>
            {maps.map((map) => (
              <option key={map.id} value={map.id} translate="no">
                {map.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <label>
        Notes
        <textarea name="notes" maxLength={1000} defaultValue={current?.notes} />
      </label>
    </Form>
  );
}

export function RunForm({
  run,
  close,
  save,
}: Pick<Props, "close" | "save"> & { run?: Run }) {
  return (
    <Form
      title={run ? "Edit run" : "New run"}
      close={close}
      submit={run ? "Save changes" : "Create run"}
      save={(form) =>
        save({ name: input(form, "name"), notes: input(form, "notes") })
      }
    >
      <label>
        Run name
        <input
          autoFocus
          name="name"
          required={!!run}
          placeholder={run ? undefined : "Automatic"}
          maxLength={80}
          pattern={run ? ".*\\S.*" : undefined}
          defaultValue={run?.name}
        />
      </label>
      <label>
        Run notes
        <textarea name="notes" maxLength={1000} defaultValue={run?.notes} />
      </label>
    </Form>
  );
}

export type UploadVideo = (
  file: File,
  progress: (n: number) => void,
) => Promise<VideoAsset>;

export function LinkForm({
  upload,
  save,
  close,
  act,
}: Props & { upload: UploadVideo }) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [asset, setAsset] = useState("");
  const [assets, setAssets] = useState<VideoAsset[]>([]);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<VideoAsset[]>("/videos", { signal })
      .then((rows) => {
        if (!signal.aborted)
          setAssets((uploaded) => [
            ...uploaded,
            ...rows.filter((v) => !uploaded.some((item) => item.id === v.id)),
          ]);
      })
      .catch(() => {
        if (!signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, []);
  const [first, setFirst] = useState(""),
    [last, setLast] = useState("");
  const [transfer, setTransfer] = useState<number>();
  const range = rangeInput(first, last);
  function addFile(file: File) {
    act(async () => {
      setTransfer(0);
      try {
        const video = await upload(file, setTransfer);
        setAssets((items) => [
          video,
          ...items.filter((v) => v.id !== video.id),
        ]);
        setAsset(video.id);
      } finally {
        setTransfer(undefined);
      }
    });
  }
  return (
    <Form
      title="Link video"
      submit="Add source"
      close={close}
      disabled={!asset || !range}
      save={() => asset && range && save({ asset_id: asset, ...range })}
    >
      <div
        className="actDrop"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          e.stopPropagation();
          if (e.currentTarget.closest("fieldset:disabled")) return;
          const files = e.dataTransfer.files;
          if (files.length === 1) addFile(files[0]);
          if (files.length > 1)
            act(async () => {
              throw new Error("Import one video at a time.");
            });
        }}
      >
        <p>
          Choose a video or drop one here. Uploaded files remain available for
          other runs.
        </p>
        {failed && (
          <p role="alert">
            Could not load existing videos. Reopen this form to retry.
          </p>
        )}
        <div className="actBar">
          <label>
            Recording
            <select value={asset} onChange={(e) => setAsset(e.target.value)}>
              <option value="">Choose video</option>
              {assets.map((v) => (
                <option translate="no" key={v.id} value={v.id}>
                  {recordingName(v.name)}
                </option>
              ))}
            </select>
          </label>
          <button type="button" onClick={() => fileInput.current?.click()}>
            <Upload size={14} />
            Upload video
          </button>
          <input
            ref={fileInput}
            hidden
            type="file"
            accept=".mp4,.mov,.avi,.webm,.mkv"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) addFile(file);
            }}
          />
        </div>
        {transfer != null && <progress value={transfer} max={1} />}
      </div>
      <p>
        Frames include both endpoints. Leave both blank for the entire video.
      </p>
      <div className="actFields">
        <label>
          First frame
          <input
            type="number"
            min="0"
            placeholder="0"
            value={first}
            onChange={(e) => setFirst(e.target.value)}
          />
        </label>
        <label>
          Last frame
          <input
            type="number"
            min="1"
            value={last}
            onChange={(e) => setLast(e.target.value)}
          />
        </label>
      </div>
      {!range && <p role="alert">End on a frame after the start.</p>}
    </Form>
  );
}
