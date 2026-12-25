import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, X } from "lucide-react";
import type { EditorState } from "../library/recording";

type BannerProps = { message: string; warning: boolean; dismiss: () => void };

export function FeedbackBanner({ message, warning, dismiss }: BannerProps) {
  if (!message) return null;
  const Icon = warning ? AlertCircle : CheckCircle2;
  return (
    <div className={warning ? "banner warn" : "banner"} role={warning ? "alert" : "status"} data-notice="">
      <Icon size={17} />
      {message}
      <button type="button" aria-label="Dismiss" onClick={dismiss}>
        <X size={17} />
      </button>
    </div>
  );
}

type Notice = { message: string; warning?: boolean; report?: boolean };

export function useEditorFeedback(initial: EditorState) {
  const [error, setError] = useState("");
  const [notice, setNotice] = useState<Notice | null>(() => {
    if (initial.draftRejected) return {
      message: "The saved setup or tracks changed. Your draft could not be restored.",
      warning: true,
    };
    return initial.draft ? { message: "Restored your setup from this session." } : null;
  });

  // A repeated hint gets its full reading time. Expiry never clears an error.
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice((current) => current === notice ? null : current), 4700);
    return () => clearTimeout(timer);
  }, [notice]);

  function clear() {
    setError("");
    setNotice(null);
  }
  const banner = (error || notice) && (
    <FeedbackBanner message={error || notice?.message || ""} warning={!!error || !!notice?.warning} dismiss={clear} />
  );
  return {
    clear, fail: setError, clearError: () => setError(""),
    notify: (message: string) => setNotice({ message }),
    /** Also shown over an open report. */
    notifyReport: (message: string) => setNotice({ message, report: true }),
    banner, reportBanner: notice?.warning || notice?.report ? banner : null,
  };
}
