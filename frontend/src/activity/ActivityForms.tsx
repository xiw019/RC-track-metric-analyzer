import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import VideoPicker from "../library/VideoPicker";
import { useLibraryRead } from "./useLibraryRead";
import type { VideoAsset } from "../types";
import {
  localDate,
  rangeInput,
  recordingName,
  revisions,
  sessionKinds,
  updated,
  type RaceEvent,
  type Track,
  type Run,
  type Activity,
} from "./model";

export type VideoUpload = (
  files: File | FileList,
  receive: (asset: VideoAsset) => void | Promise<void>,
) => void;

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

type Props = { close: () => void; save: (data: object) => void };

export function EventForm({
  event,
  close,
  save,
}: {
  event: RaceEvent;
  close: () => void;
  save: (name: string) => void;
}) {
  return (
    <Form
      title="Rename event"
      submit="Save changes"
      close={close}
      save={(form) => {
        const name = input(form, "name");
        if (name) save(name);
      }}
    >
      <p>This name applies to every session in the event.</p>
      <label>
        Event name
        <input name="name" required maxLength={120} defaultValue={event.name} />
      </label>
    </Form>
  );
}

export function SessionForm({
  current,
  close,
  save,
  tracks,
  events,
  createEvent,
}: Props & {
  current?: Activity;
  tracks: Track[];
  events: RaceEvent[];
  createEvent: (name: string, select: (id: string) => void) => void;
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
          maxLength={120}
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
              maxLength={120}
              value={eventName}
              onChange={(e) => setEventName(e.target.value)}
            />
          </label>
          <button
            type="button"
            disabled={!eventName.trim()}
            onClick={() => createEvent(eventName.trim(), (id) => {
              setEventId(id);
              setEventName("");
            })}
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
            maxLength={120}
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
        <textarea name="notes" maxLength={4000} defaultValue={current?.notes} />
      </label>
    </Form>
  );
}

export function RunForm({
  run,
  close,
  save,
}: Props & { run?: Run }) {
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
          maxLength={120}
          pattern={run ? ".*\\S.*" : undefined}
          defaultValue={run?.name}
        />
      </label>
      <label>
        Run notes
        <textarea name="notes" maxLength={4000} defaultValue={run?.notes} />
      </label>
    </Form>
  );
}

export function LinkForm({ save, close, upload }: Props & { upload: VideoUpload }) {
  const [asset, setAsset] = useState("");
  const [uploaded, setUploaded] = useState<VideoAsset[]>([]);
  const { result, warning } = useLibraryRead<VideoAsset[]>("/videos");
  const assets = useMemo(() => {
    const rows = result?.data ?? [];
    if (!uploaded.length) return rows;
    const known = new Set(uploaded.map((v) => v.id));
    return [...uploaded, ...rows.filter((v) => !known.has(v.id))];
  }, [result, uploaded]);
  const [first, setFirst] = useState(""),
    [last, setLast] = useState("");
  const range = rangeInput(first, last);
  function addFile(files: File | FileList) {
    upload(files, (video) => {
      setUploaded((items) => updated(items, video));
      setAsset(video.id);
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
          if (!e.currentTarget.closest("fieldset:disabled")) addFile(e.dataTransfer.files);
        }}
      >
        <p>
          Choose a video or drop one here. Uploaded files remain available for
          other runs.
        </p>
        {warning}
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
          <VideoPicker size={14} onPick={addFile}>
            Upload video
          </VideoPicker>
        </div>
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
