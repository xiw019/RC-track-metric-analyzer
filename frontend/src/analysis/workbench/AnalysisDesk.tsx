/// <reference types="vite/client" />
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { speedTicks, speedStops, trends } from "../../replay/speedColors";
import { drawCircuit, generateCircuit } from "../../replay/circuitLayer";
import { attachLanguage, toggleLanguage, tr } from "../../locale/Language";
import { useRef, useEffect, useState } from "react";
import type { Library } from "../../types";
import type { recordingSession } from "./session";
import theme from "../../theme.css?raw";
import layout from "./desk.html?raw";
import styles from "./desk.css?raw";
import * as alignment from "./alignment";
import channels from "./channels.js?raw";
import controls from "./controls.js?raw";
import visuals from "./visuals.js?raw";
import views from "./views.js?raw";
import timeline from "./timeline.js?raw";
import playback from "./playback.js?raw";

// Only static bundled source enters srcDoc. All recording data crosses the
// mountDesk boundary as values after the isolated layout has loaded.
const documentSource = layout
  .replace("<!-- styles -->", () => "<style>" + theme + styles + "</style>")
  .replace(
    "<!-- scripts -->",
    () =>
      '<script>(()=>{"use strict";' +
      [controls, visuals, channels, views, timeline, playback].join("\n") +
      "})()</script>",
  );

type Props = {
  archived?: boolean;
  showLibrary?: boolean;
  onSessions?: () => void;
  onActivities?: () => void;
  data: ReturnType<typeof recordingSession>;
  library: Library;
  choose: (id: string) => void;
  exit: (mode: "scale" | "select" | "review" | "finish", frame: number) => void;
};
type Desk = Window & {
  mountDesk: (props: Props & { display: object }) => void;
};

export default function AnalysisDesk(props: Props) {
  const { mode, unit, changeDisplay } = useReplayDisplay();
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const frame = useRef<HTMLIFrameElement>(null);
  const disconnect = useRef<() => void>(() => {});
  useEffect(() => () => disconnect.current(), []);
  return failed ? (
    <section className="banner warn" role="alert">
      <span>Could not open analysis.</span>
      <button
        onClick={() => {
          retry((n) => n + 1);
          setFailed(false);
        }}
      >
        Retry
      </button>
      {props.archived ? (
        <button onClick={() => props.exit("review", props.data.first)}>
          Back to sessions
        </button>
      ) : (
        <select
          aria-label="Session"
          value={props.data.key}
          onChange={(e) => props.choose(e.target.value)}
        >
          {props.library.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name}
            </option>
          ))}
        </select>
      )}
    </section>
  ) : (
    <iframe
      key={attempt}
      ref={frame}
      title="Session analysis"
      srcDoc={documentSource}
      style={{
        position: "fixed",
        inset: 0,
        width: "100%",
        height: "100%",
        border: 0,
        zIndex: 2400,
        background: "var(--bg)",
      }}
      onLoad={() => {
        const child = frame.current?.contentWindow as Desk | null;
        if (!child?.mountDesk) {
          setFailed(true);
          return;
        }
        try {
          child.mountDesk({
            ...props,
            display: {
              alignment,
              unit,
              toggleLanguage,
              tr,
              speedTicks,
              speedStops,
              trends,
              generateCircuit,
              drawCircuit,
              setUnit: (next: typeof unit) =>
                changeDisplay({ mode, unit: next }),
            },
          });
          disconnect.current();
          disconnect.current = attachLanguage(
            child.document,
            props.data.cars.map((c) => c.name),
          );
          child.focus();
        } catch (error) {
          console.error("Analysis initialization failed", error);
          setFailed(true);
        }
      }}
    />
  );
}
