/// <reference types="vite/client" />
import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeft } from "lucide-react";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { drawCircuit, generateCircuit } from "../../replay/circuitLayer";
import { attachLanguage, toggleLanguage, tr } from "../../locale/Language";
import RunWorkbench from "./RunWorkbench";
import styles from "./desk.css?inline";
import { replayHistory } from "./history";
import { createDesk, type DeskInput } from "./desk.js";

const historyFor = replayHistory();

type Props = Omit<DeskInput, "display" | "onRunData"> & {
  historyKey: string;
  blocked: boolean;
};

export default function AnalysisDesk(props: Props) {
  const { data, historyKey, blocked, library } = props;
  const display = useReplayDisplay();
  const [insights, setInsights] = useState(false);
  const [failed, setFailed] = useState(false);
  const [root, setRoot] = useState<ShadowRoot | null>(null);
  const attach = useCallback((host: HTMLElement | null) => {
    setRoot(
      host ? (host.shadowRoot ?? host.attachShadow({ mode: "open" })) : null,
    );
  }, []);
  const controller = useRef<ReturnType<typeof createDesk> | null>(null);
  const trigger = useRef<HTMLElement | null>(null);
  const latest = useRef({ props, display });
  useLayoutEffect(() => {
    latest.current = { props, display };
  });

  // React owns the shell. Only a new recording replaces the media, playback
  // clock and chart caches. A modal or a display preference keeps them alive.
  useLayoutEffect(() => {
    if (!root || failed) return;
    let disconnect: (() => void) | undefined;
    let desk: ReturnType<typeof createDesk> | undefined;
    function release() {
      disconnect?.();
      desk?.dispose();
      controller.current = null;
      trigger.current = null;
    }
    try {
      desk = createDesk(root);
      controller.current = desk;
      const rememberFocus = () => {
        trigger.current = root.activeElement as HTMLElement | null;
      };
      desk.mount({
        data,
        library: latest.current.props.library,
        choose(id) {
          // Only a failed switch returns to this instance.
          rememberFocus();
          latest.current.props.choose(id);
        },
        onActivities: () => latest.current.props.onActivities(),
        exit(mode, position) {
          if (mode === "finish") rememberFocus();
          latest.current.props.exit(mode, position);
        },
        onRunData() {
          rememberFocus();
          setInsights(true);
        },
        display: {
          ...historyFor(data, historyKey),
          unit: latest.current.display.unit,
          toggleLanguage,
          tr,
          generateCircuit,
          drawCircuit,
          setUnit(unit) {
            const { mode, changeDisplay } = latest.current.display;
            changeDisplay({ mode, unit });
          },
        },
      });
      disconnect = attachLanguage(
        root,
        data.cars.map((c) => c.name),
      );
      (root.host as HTMLElement).focus({ preventScroll: true });
    } catch (error) {
      release();
      console.error("Analysis initialization failed", error);
      setFailed(true);
      return;
    }
    return release;
  }, [root, data, historyKey, failed]);

  useLayoutEffect(() => {
    controller.current?.update(library, display.unit);
  }, [library, display.unit]);
  useLayoutEffect(() => {
    if (blocked || insights || !trigger.current) return;
    trigger.current.focus({ preventScroll: true });
    trigger.current = null;
  }, [blocked, insights]);

  if (failed)
    return (
      <section className="banner warn" role="alert">
        <span>Could not open analysis.</span>
        <button onClick={() => setFailed(false)}>Retry</button>
        <button className="backToRuns" onClick={props.onActivities}>
          <ArrowLeft size={18} strokeWidth={2.4} aria-hidden="true" />
          Back to runs
        </button>
      </section>
    );

  return (
    <>
      <section
        data-analysis-desk=""
        aria-label="Run analysis"
        ref={attach}
        tabIndex={-1}
        inert={insights || blocked}
      >
        {root &&
          createPortal(
            <>
              <style>{styles}</style>
              <div id="app">
                <header>
                  <div className="brand">
                    <i />
                    RC TRACK STUDIO
                  </div>
                  <nav id="primary" />
                  <div className="sp" />
                  <nav className="secondary" id="tools" />
                </header>
                <div className="line" id="ctx" />
                <main id="main" />
                <footer id="foot" />
              </div>
            </>,
            root,
          )}
      </section>
      {insights && (
        <div className="replayInsights">
          <RunWorkbench
            title={data.title}
            source={{ kind: "recording", replay: data }}
            back={() => setInsights(false)}
          />
        </div>
      )}
    </>
  );
}
