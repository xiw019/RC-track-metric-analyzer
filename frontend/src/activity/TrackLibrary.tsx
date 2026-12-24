import { useEffect, useState } from "react";
import { Map as MapIcon, Plus } from "lucide-react";
import { api } from "../api";
import { hasRuns, mapSources, type Activity, type SessionItem, type Track } from "./model";

import LayoutEditor from "./LayoutEditor";
export { TrackMap } from "./MetricMap";

type Props = {
  tracks: Track[];
  sessions: SessionItem[];
  publish: (path: string, body: object, done?: () => void) => void;
};

export default function TrackLibrary({ tracks, sessions, publish }: Props) {
  const [library, setLibrary] = useState(() =>
    sessions.every(hasRuns) ? mapSources(sessions) : undefined,
  );
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  // This is the only screen that needs sources from every Session.
  useEffect(() => {
    if (library) return;
    const controller = new AbortController();
    const { signal } = controller;
    setError("");
    api<Activity[]>("/activities", { signal })
      .then((all) => {
        if (!signal.aborted) setLibrary(mapSources(all));
      })
      .catch((error) => {
        if (!signal.aborted) setError(error.message);
      });
    return () => controller.abort();
  }, [attempt, library]);
  const [selected, select] = useState("");
  const track = tracks.find((t) => t.id === selected) ?? tracks[0];
  const [trackName, setTrackName] = useState("");
  if (!library)
    return error ? (
      <div className="banner warn" role="alert">
        <span>{error}</span>
        <button onClick={() => retry((n) => n + 1)}>Retry</button>
      </div>
    ) : <p role="status">Working…</p>;
  return (
    <>
      <div className="actRail">
        <h2>
          <MapIcon size={16} />
          Track library
        </h2>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            publish("", { name: trackName.trim() });
            select("");
          }}
        >
          <label>
            Track name
            <input
              required
              maxLength={80}
              value={trackName}
              onChange={(e) => setTrackName(e.target.value)}
            />
          </label>
          <button className="cta" disabled={!trackName.trim()}>
            <Plus size={15} />
            Create track
          </button>
        </form>
        {tracks.map((t) => (
          <button
            key={t.id}
            className="actPick"
            aria-pressed={track?.id === t.id}
            onClick={() => select(t.id)}
          >
            <strong translate="no">{t.name}</strong>
            <small>
              <span>Layouts</span> · {t.layouts.length}
            </small>
          </button>
        ))}
      </div>
      <div className="actMain">
        <h2 translate="no">{track?.name}</h2>
        <p>
          Review a Run outline or draw a map in metres. Earlier revisions stay
          available.
        </p>
        {track && (
          <>
            <form
              className="actBar"
              key={track.id + "/" + track.layouts.length}
              onSubmit={(e) => {
                e.preventDefault();
                const name = String(
                  new FormData(e.currentTarget).get("name"),
                ).trim();
                if (name) publish("/" + track.id + "/layouts", { name });
              }}
            >
              <label>
                Layout name
                <input name="name" required maxLength={80} pattern=".*\S.*" />
              </label>
              <button>
                <Plus size={15} />
                Add layout
              </button>
            </form>
            {track.layouts.map((layout) => (
              <section className="actRun" key={layout.id}>
                <h3 translate="no">{layout.name}</h3>
                <LayoutEditor
                  revisions={layout.revisions}
                  library={library}
                  publish={(draft, done) =>
                    publish(
                      "/" + track.id + "/layouts/" + layout.id + "/revisions",
                      draft,
                      done,
                    )
                  }
                />
              </section>
            ))}
          </>
        )}
      </div>
    </>
  );
}
