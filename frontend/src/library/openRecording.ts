import type { AnalysisChoice } from "../activity/model";
import { restoreDraft, type Draft } from "./drafts.ts";
import { editorSource, type EditorState } from "./recording.ts";

export async function openRecording(
  choice: (Pick<EditorState, "sources" | "job"> & { source: AnalysisChoice }) | undefined,
  drafts: Map<string, Draft>,
  signal: AbortSignal,
): Promise<EditorState> {
  signal.throwIfAborted();
  if (!choice) throw new Error("Run source unavailable.");
  const source = editorSource(choice.source);
  const { video, setup } = await source.metadata(signal);
  const result = video.tracked ? await source.report(signal) : null;
  signal.throwIfAborted();
  const previous = choice.job ? undefined : drafts.get(source.key);
  const draft = restoreDraft(previous, video, result, setup);
  return {
    ...choice, source, video, setup, result, draft,
    draftRejected: !!previous && !draft, fresh: !video.tracked,
  };
}
