import { useMemo, useState, type ReactNode } from "react";
import { Flag, MapPin, Plus, Radio, ScanSearch, Trash2, Trophy } from "lucide-react";
import VideoPicker from "../library/VideoPicker";
import {
  revisions,
  runChoices,
  sessionKinds,
  type Activity,
  type AnalysisChoice,
  type RaceEvent,
  type Run,
  type RunReview,
  type Track,
} from "./model";
import { LinkForm, RunForm } from "./ActivityForms";
import { TrackMap } from "./MetricMap";
import { TrackMatch } from "./TrackMatch";
import CameraView from "./CameraAlignment";
import PracticeHistory from "../live/PracticeHistory";
import RunList from "./RunList";

type RunPanel = { kind: "run"; run?: Run } | { kind: "link"; run: Run };
export type Panel =
  | RunPanel
  | { kind: "edit" }
  | { kind: "event"; event: RaceEvent }
  | { kind: "new"; camera?: boolean };

type Props = {
  session: Activity;
  readOnly: boolean;
  event?: RaceEvent;
  tracks: Track[];
  panel?: RunPanel;
  edit: (panel?: Panel) => void;
  act: (job: () => Promise<void>) => Promise<void>;
  save: (path: string, body: object, method?: "POST" | "PUT") => void;
  remove: (run?: Run) => void;
  open: (id: string) => void;
  importRun: (file: File) => void;
  camera?: () => void;
  review: (run: Run, target: RunReview | "open") => void;
};

function RecordingTool({ choices, tool, children }: {
  choices: AnalysisChoice[];
  tool: "identify" | "align";
  children: (linkId: string) => ReactNode;
}) {
  const [linkId, select] = useState("");
  const identify = tool === "identify";
  if (!linkId) {
    const open = () => select(choices[0].id);
    if (!identify) return <div><button onClick={open}>Align camera</button></div>;
    return (
      <button onClick={open}>
        <ScanSearch size={15} />
        Identify track
      </button>
    );
  }
  return (
    <section className="actRun" tabIndex={-1}>
      <div className="actBar">
        <label>
          {identify ? "Recording to identify" : "Camera source"}
          <select value={linkId} onChange={(e) => select(e.target.value)}>
            {choices.map(({ id, name }) => (
              <option key={id} translate="no" value={id}>{name}</option>
            ))}
          </select>
        </label>
        <button onClick={() => select("")}>
          {identify ? "Close matching" : "Close alignment"}
        </button>
      </div>
      {children(linkId)}
    </section>
  );
}

function Overview({
  session,
  readOnly,
  event,
  tracks,
  edit,
  panel,
  remove,
  act,
}: Props) {
  const revisionId = session.track_revision_id;
  const map = useMemo(
    () =>
      revisionId
        ? revisions(tracks).find((r) => r.id === revisionId)
        : undefined,
    [tracks, revisionId],
  );
  const editing = !!panel;
  const choices = useMemo(
    () => editing || readOnly ? [] : runChoices(session),
    [editing, readOnly, session],
  );
  return (
    <>
      <div className="actBar actOverview">
        <div>
          <small>
            <time>{session.date}</time> ·{" "}
            <span>{sessionKinds[session.kind]}</span>
          </small>
          <h2 translate="no">{session.name}</h2>
          <div className="actMeta">
            {(map || session.track_name) && (
              <span translate="no">
                <MapPin size={15} />
                {map?.label || session.track_name}
              </span>
            )}
            {event && (
              <span translate="no">
                <Trophy size={15} />
                {event.name}
              </span>
            )}
          </div>
        </div>
        {map && <TrackMap revision={map.revision} />}
        {event && !editing && (
          <button
            disabled={readOnly}
            onClick={() => edit({ kind: "event", event })}
          >
            Rename event
          </button>
        )}
        {!editing && (
          <>
            <button disabled={readOnly} onClick={() => edit({ kind: "edit" })}>
              Edit session
            </button>
            <button
              className="trashDelete"
              title="Delete session"
              aria-label="Delete session"
              disabled={readOnly}
              onClick={() => remove()}
            >
              <Trash2 size={16} />
            </button>
          </>
        )}
      </div>
      {choices.length > 0 && (
        <RecordingTool key={"identify/" + session.version} choices={choices} tool="identify">
          {(id) => <TrackMatch key={id} url={`/track-library/matches/${session.id}/${id}`} />}
        </RecordingTool>
      )}
      {map && choices.length > 0 && (
        <RecordingTool key={"align/" + session.version} choices={choices} tool="align">
          {(id) => {
            const url = `/track-library/registrations/${session.id}/${map.id}/${id}`;
            return <CameraView key={url} url={url} revision={map.revision} act={act} />;
          }}
        </RecordingTool>
      )}
      {session.notes && (
        <p className="actNotes" translate="no">
          {session.notes}
        </p>
      )}
    </>
  );
}

function RunActions({ camera, importRun, panel, readOnly }: Props) {
  return (
    <>
      {camera && (
        <button
          className={panel ? undefined : "cameraEntry"}
          disabled={readOnly}
          onClick={camera}
        >
          <Radio size={16} /> Live run
        </button>
      )}
      <VideoPicker
        disabled={readOnly}
        onPick={importRun}
        title={
          panel || readOnly
            ? undefined
            : "Drop a video on this session to add a new run."
        }
      >
        Add run from video
      </VideoPicker>
    </>
  );
}

function Runs(props: Props) {
  const { session, readOnly, edit, save, act, open, remove, review, camera } =
    props;
  const panel = readOnly ? undefined : props.panel;
  const { runs } = session;
  const close = () => edit();
  const path = "/" + session.id + "/runs";
  if (panel?.kind === "link")
    return (
      <>
        <h3 translate="no">{panel.run.name}</h3>
        <LinkForm
          act={act}
          close={close}
          save={(body) => save(path + "/" + panel.run.id + "/sources", body)}
        />
      </>
    );
  if (panel?.kind === "run") {
    const { run } = panel;
    return (
      <>
        {camera && !run && (
          <div className="actBar">
            <RunActions {...props} />
          </div>
        )}
        <RunForm
          run={run}
          close={close}
          save={(body) =>
            run ? save(path + "/" + run.id, body, "PUT") : save(path, body)
          }
        />
      </>
    );
  }
  function move(index: number) {
    const ids = runs.map((run) => run.id);
    [ids[index - 1], ids[index]] = [ids[index], ids[index - 1]];
    save("/" + session.id + "/order", { ids }, "PUT");
  }
  return (
    <>
      <div className="actBar">
        <h2 data-runs-heading tabIndex={-1}>
          <Flag size={16} />
          <span>Runs</span> <small>{runs.length}</small>
        </h2>
        <RunActions {...props} />
        <button
          className="cta"
          disabled={readOnly}
          onClick={() => edit({ kind: "run" })}
        >
          <Plus size={16} /> New run
        </button>
      </div>
      {!runs.length && (
        <p className="actHint">
          Add one run for each outing. Link clips or cameras to the same run.
        </p>
      )}
      {!readOnly && (
        <PracticeHistory key={session.id + "/" + session.version} session={session.id}
          runNames={Object.fromEntries(runs.map((run) => [run.id, run.name]))} />
      )}
      <RunList
        runs={runs}
        readOnly={readOnly}
        review={review}
        move={move}
        edit={(run) => edit({ kind: "run", run })}
        trash={remove}
        linkVideo={(run) => edit({ kind: "link", run })}
        open={open}
      />
    </>
  );
}

export default function SessionView(props: Props) {
  return (
    <>
      <Overview {...props} />
      <Runs {...props} />
    </>
  );
}
