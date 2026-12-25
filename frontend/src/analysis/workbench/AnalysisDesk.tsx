/// <reference types="vite/client" />
import { Component, type SyntheticEvent, useCallback, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeft } from "lucide-react";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { drawCircuit, generateCircuit } from "../../replay/circuitLayer";
import { attachLanguage, toggleLanguage, tr } from "../../locale/Language";
import RunWorkbench from "./RunWorkbench";
import styles from "./desk.css?inline";
import metricStyles from "../trackMetrics.css?inline";
import { useMetrics } from "../useMetrics";
import { replayHistory } from "./history";
import { createReport, type DeskInput, type Report } from "./report";
import type { AnalysisChoice } from "../../activity/model";
import ReportView, { type ExportKind } from "./ReportView";
import TrackNotice from "../../TrackNotice";

const historyFor = replayHistory();

type Props = Omit<DeskInput, "display" | "onRunData"> & {
  library: AnalysisChoice[];
  historyKey: string;
  blocked: boolean;
  exportRun?: (kind: ExportKind) => void;
};

// A failed report must leave the Session and the editor draft reachable.
export default class AnalysisDesk extends Component<Props> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return <ReportHost {...this.props} />;
    return (
      <section className="banner warn" role="alert">
        <span>Could not open analysis.</span>
        <button onClick={() => this.setState({ failed: false })}>Retry</button>
        <button className="backToRuns" onClick={this.props.onActivities}>
          <ArrowLeft size={18} strokeWidth={2.4} aria-hidden="true" />
          Back to runs
        </button>
      </section>
    );
  }
}

function ReportHost(props: Props) {
  const { data, historyKey, blocked, library } = props;
  const display = useReplayDisplay();
  const metrics = useMetrics(data.version ? data.owner : undefined, data.version);
  const [insights, setInsights] = useState(false);
  const [root, setRoot] = useState<ShadowRoot | null>(null);
  const attach = useCallback((host: HTMLElement | null) => {
    setRoot(
      host ? (host.shadowRoot ?? host.attachShadow({ mode: "open" })) : null,
    );
  }, []);
  const [view, setView] = useState<{ desk: Report }>();
  const trigger = useRef<HTMLElement | null>(null);
  const latest = useRef({ props, display });
  useLayoutEffect(() => {
    latest.current = { props, display };
  });

  // React owns the shell. Only a new recording replaces the media, playback
  // clock and chart caches. A modal or a display preference keeps them alive.
  useLayoutEffect(() => {
    if (!root) return;
    const rememberFocus = () => {
      trigger.current = root.activeElement as HTMLElement | null;
    };
    const desk = createReport(root, {
      data,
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
        setUnit: (unit) => latest.current.display.setUnit(unit),
      },
    }, () => {
      setView({ desk });
    });
    setView({ desk });
    (root.host as HTMLElement).focus({ preventScroll: true });
    return () => {
      desk.dispose();
      trigger.current = null;
    };
  }, [root, data, historyKey]);

  const desk = view?.desk;
  const page = desk?.state.page;
  useLayoutEffect(() => {
    if (root && desk) return attachLanguage(root, desk.state.data.cars.map((car) => car.name));
  }, [root, desk]);
  useLayoutEffect(() => {
    desk?.setUnit(display.unit);
  }, [desk, display.unit]);
  useLayoutEffect(() => {
    if (page === 3) root?.querySelector(".rowpick.sel")?.scrollIntoView({ block: "nearest" });
  }, [page, root]);
  useLayoutEffect(() => {
    if (!view || !root) return;
    view.desk.paint();
    if (!blocked && !insights && document.activeElement === document.body)
      (root.host as HTMLElement).focus({ preventScroll: true });
  }, [view, root]);
  useLayoutEffect(() => {
    if (blocked || insights || !trigger.current) return;
    trigger.current.focus({ preventScroll: true });
    trigger.current = null;
  }, [blocked, insights]);

  // Inert blocks user input but a control can still receive a queued click during a Run switch.
  const inactive = insights || blocked;
  const guard = inactive ? (event: SyntheticEvent) => event.stopPropagation() : undefined;
  return (
    <>
      {!data.hasCalibration && (
        <TrackNotice
          state="missing"
          source={historyKey}
          setUp={blocked ? undefined : () => desk?.leave("scale")}
        />
      )}
      <section
        data-analysis-desk=""
        aria-label="Run analysis"
        ref={attach}
        tabIndex={-1}
        inert={inactive}
        onClickCapture={guard}
        onChangeCapture={guard}
        onInputCapture={guard}
        onPointerDownCapture={guard}
        onPointerMoveCapture={guard}
        onKeyDown={(e) => {
          if (!desk || inactive || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
          const tag = (e.nativeEvent.composedPath()[0] as Element).tagName;
          if (e.key === "Escape" && !document.fullscreenElement && tag !== "SELECT") {
            e.preventDefault();
            desk.home();
          } else if (tag !== "INPUT" && tag !== "SELECT") {
            if (e.code === "Space" && tag !== "BUTTON") {
              e.preventDefault();
              desk.play();
            } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
              e.preventDefault();
              desk.step(e.key === "ArrowLeft" ? -1 : 1);
            }
          }
        }}
      >
        {root &&
          createPortal(
            <>
              <style>{styles + metricStyles}</style>
              {desk && <ReportView desk={desk} library={library} metrics={data.version ? metrics : undefined} exportRun={props.exportRun} />}
            </>,
            root,
          )}
      </section>
      {insights && data.owner && (
        <div className="replayInsights">
          <RunWorkbench
            title={data.title}
            owner={data.owner}
            revision={data.version}
            now={desk?.clock.read()}
            backTo="Back to replay"
            back={() => {
              setInsights(false);
              // A vehicle assignment can change the name and the joined laps.
              metrics.reload();
            }}
            placeLine={() => {
              setInsights(false);
              desk?.leave("finish");
            }}
          />
        </div>
      )}
    </>
  );
}
