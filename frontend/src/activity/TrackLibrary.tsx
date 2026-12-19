import { useState } from "react";
import { Map as MapIcon, Plus } from "lucide-react";
import type { Track } from "./model";

import LayoutEditor from "./LayoutEditor";
export { TrackMap } from "./MetricMap";

type Props = {
  tracks: Track[];
  library: { id: string; name: string }[];
  publish: (path: string, body: object, done?: () => void) => void;
};

export default function TrackLibrary({ tracks, library, publish }: Props) {
  const [selected, select] = useState("");
  const track = tracks.find((t) => t.id === selected) ?? tracks[0];
  const [trackName, setTrackName] = useState("");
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
