import { api } from "../api.ts";
import type { Result, Video } from "../types";
import { restoreDraft, type Draft } from "./drafts.ts";
import { recordingCal, type EditorState } from "./recording.ts";

export async function openRecording(
  choice: Pick<EditorState, "source" | "sources" | "job"> | undefined,
  drafts: Map<string, Draft>,
  signal: AbortSignal,
): Promise<EditorState> {
  signal.throwIfAborted();
  if (!choice) throw new Error("Run source unavailable.");
  const { id } = choice.source;
  const path = "/videos/" + id;
  const video = await api<Video>(path, { signal });
  signal.throwIfAborted();
  if (video.id !== id || video.source_start == null)
    throw new Error("Run source unavailable.");

  const result = video.tracked
    ? await api<Result>(path + "/results", { signal })
    : null;
  signal.throwIfAborted();
  const draft = choice.job
    ? undefined
    : restoreDraft(drafts.get(id), video, result, recordingCal(video));
  return { ...choice, video, result, draft, fresh: !video.tracked };
}
