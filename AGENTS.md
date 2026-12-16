# Working on RC Track Studio

Read [HANDOFF](HANDOFF.md) and [the project checklist](docs/ProjectChecklist.md) before choosing a task. Inspect Git status, local changes, the actual branch and incoming work. If the user gives new directions, follow them and reconcile the checklist.

## Ownership

* **Coordinator** owns the active branch, resolves API contracts, keeps one checklist and integrates reviewed commits. Assign independent worktrees when parallel agents are requested. A role is a responsibility that one person or agent can cover.
* **Domain** owns pure activity values and invariants. Keep storage, HTTP and video libraries outside the domain.
* **Application** owns catalogue transactions, owner access, source identity and result isolation. Preserve the legacy snapshot API.
* **Workspace** owns the React workflow, translations, stale request handling and browser checks.
* **Track Library** owns geometry, immutable revisions and validation for both grid and gridless layouts.
* **Verification** compares the working implementation with the baseline and reports unresolved differences independently of implementation claims.

## At each handoff

1. Claim one checklist item with a named owner and record the baseline commit. Agree on shared contracts before editing overlapping files.
2. Implement a coherent change on an independent branch. Preserve local edits and keep each stage in a separate commit.
3. Use `python dev.py changed` for ordinary edits. Inspect `python dev.py changed --base origin/main --plan` for branch scope after committing. Use the [verification checklist](HANDOFF.md#verification-checklist) before integration and release. Report the commands actually run and any gaps. Keep recordings, weights, installers, local data and private captures out of Git.
4. Link the evidence and record remaining risks before marking an item done. Record the recovery path. Return control to the coordinator for integration.
5. Communicate with the user in Chinese. Write code, comments and project documents in English. Merge into main, push, release or update a desktop installation only when the user authorizes that action.
