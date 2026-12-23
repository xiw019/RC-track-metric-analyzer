import type { AnalysisChoice } from "../activity/model";
import { restoreDraft, type Draft } from "./drafts.ts";
import { editorSource, recordingCal, type EditorState } from "./recording.ts";

export async function openRecording(
  choice: (Pick<EditorState, "sources" | "job"> & { source: AnalysisChoice }) | undefined,
  drafts: Map<string, Draft>,
  signal: AbortSignal,
): Promise<EditorState> {
  signal.throwIfAborted();
  if (!choice) throw new Error("Run source unavailable.");
  const source = editorSource(choice.source);
  const video = await source.metadata(signal);
  const result = video.tracked ? await source.report(signal) : null;
  signal.throwIfAborted();
  const draft = choice.job
    ? undefined
    : restoreDraft(drafts.get(source.key), video, result, recordingCal(video));
  return { ...choice, source, video, result, draft, fresh: !video.tracked };
}
