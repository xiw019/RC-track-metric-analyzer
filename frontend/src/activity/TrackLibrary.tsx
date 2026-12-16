import { useState } from "react";
import { Map as MapIcon, Plus } from "lucide-react";
import type { Library } from "../types";
import { recordingName, type Track } from "./model";

type Props = {
  tracks: Track[];
  library: Library;
  publish: (path: string, body: object) => void;
};

function TrackMap({
  revision,
}: {
  revision: Track["layouts"][number]["revisions"][number];
}) {
  const { outer, holes } = revision;
  const x = outer.map((point) => point[0]),
    y = outer.map((point) => point[1]);
  const left = Math.min(...x),
    top = Math.min(...y);
  const width = Math.max(...x) - left,
    height = Math.max(...y) - top;
  const pad = Math.max(width, height) * 0.08;
  return (
    <svg
      role="img"
      aria-label="Track limits"
      viewBox={[left - pad, top - pad, width + 2 * pad, height + 2 * pad].join(
        " ",
      )}
    >
      <path
        d={[outer, ...holes]
          .map((ring) => "M" + ring.map((p) => p.join(" ")).join("L") + "Z")
          .join(" ")}
        fill="var(--accent-tint)"
        stroke="var(--grid-mark)"
        fillRule="evenodd"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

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
          Choose a video with a calibrated track and saved limits to publish a
          map. Older versions stay available.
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
                {!!layout.revisions.length && (
                  <div className="actMaps">
                    {layout.revisions.map((rev) => (
                      <figure key={rev.id}>
                        <TrackMap revision={rev} />
                        <figcaption>v{rev.number}</figcaption>
                      </figure>
                    ))}
                  </div>
                )}
                {library.length > 0 ? (
                  <form
                    className="actBar"
                    onSubmit={(e) => {
                      e.preventDefault();
                      const video_id = new FormData(e.currentTarget).get(
                        "video",
                      );
                      publish(
                        "/" + track.id + "/layouts/" + layout.id + "/revisions",
                        { video_id },
                      );
                    }}
                  >
                    <label>
                      Reference video
                      <select required name="video" defaultValue="">
                        <option value="">Choose video</option>
                        {library.map((v) => (
                          <option translate="no" value={v.id} key={v.id}>
                            {recordingName(v.name)}
                          </option>
                        ))}
                      </select>
                    </label>
                    <button>Publish revision</button>
                  </form>
                ) : (
                  <p>Import a video to publish a map.</p>
                )}
              </section>
            ))}
          </>
        )}
      </div>
    </>
  );
}
