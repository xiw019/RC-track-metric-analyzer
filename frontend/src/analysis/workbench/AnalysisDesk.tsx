/// <reference types="vite/client" />
import { ArrowLeft } from "lucide-react";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { measuredSpeedColor, speedTicks, speedStops, trendFor, trends } from "../../replay/speedColors";
import { drawCircuit, generateCircuit } from "../../replay/circuitLayer";
import { attachLanguage, toggleLanguage, tr } from "../../locale/Language";
import { useRef, useEffect, useState } from "react";
import type { Mode } from "../../flow/navigation";
import type { AnalysisChoice } from "../../activity/model";
import type { recordingSession } from "./session";
import RunWorkbench from "./RunWorkbench";
import theme from "../../theme.css?raw";
import layout from "./desk.html?raw";
import styles from "./desk.css?raw";
import { replayHistory } from "./history";
import * as selection from "./selection";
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

const historyFor = replayHistory();

type Props = {
  historyKey: string;
  blocked: boolean;
  onActivities: () => void;
  data: ReturnType<typeof recordingSession>;
  library: AnalysisChoice[];
  choose: (id: string) => void;
  exit: (mode: Mode, frame: number) => void;
};
type Desk = Window & {
  mountDesk: (
    props: Props & { display: object; onRunData: () => void },
  ) => void;
};

export default function AnalysisDesk(props: Props) {
  const { mode, unit, changeDisplay } = useReplayDisplay();
  const [insights, setInsights] = useState(false);
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const frame = useRef<HTMLIFrameElement>(null);
  // The finish dialog belongs to the parent document. A native dialog cannot
  // put focus back on the specific button inside this frame.
  const finishTrigger = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (props.blocked) return;
    finishTrigger.current?.focus();
    finishTrigger.current = null;
  }, [props.blocked]);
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
      <button className="backToRuns" onClick={props.onActivities}>
        <ArrowLeft size={18} strokeWidth={2.4} aria-hidden="true" />
        Back to runs
      </button>
    </section>
  ) : (
    <>
      <iframe
        inert={insights || props.blocked}
        key={attempt}
        ref={frame}
        title="Run analysis"
        allowFullScreen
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
              exit(mode, position) {
                if (mode === "finish")
                  finishTrigger.current = child.document.querySelector<HTMLElement>(":focus");
                props.exit(mode, position);
              },
              onRunData: () => setInsights(true),
              display: {
                ...historyFor(props.data, props.historyKey),
                alignment,
                selection,
                unit,
                toggleLanguage,
                tr,
                speedColor: measuredSpeedColor,
                trendFor,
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
      {insights && (
        <div className="replayInsights">
          <RunWorkbench
            title={props.data.title}
            source={{ kind: "recording", replay: props.data }}
            back={() => {
              setInsights(false);
              frame.current?.focus();
            }}
          />
        </div>
      )}
    </>
  );
}
