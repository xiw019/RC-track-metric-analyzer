import type { Job } from "../types";

export type TrackingProgressJob = Job & {
  reconnecting?: boolean;
  cancelUnconfirmed?: boolean;
};

// Job IDs are used directly as a single segment in status and cancellation URLs.
export function validJobId(id: string): boolean {
  return typeof id === "string" && /^[A-Za-z0-9_-]+$/.test(id);
}

export function checkedJob(job: Job, sourceId: string, expectedId?: string): Job {
  if (
    !validJobId(job?.id) ||
    job.video_id !== sourceId ||
    (expectedId !== undefined && job.id !== expectedId)
  )
    throw new Error("Tracking status does not match this Run source.");
  return job;
}
