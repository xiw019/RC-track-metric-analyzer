# Working on RC Track Studio

Read [HANDOFF](HANDOFF.md) and [the project checklist](docs/ProjectChecklist.md) before choosing a task. Inspect Git status, local changes, the actual branch and incoming work. If the user gives new directions, follow them and reconcile the checklist.

## Ownership

* **Coordinator** owns the active branch, resolves API contracts, keeps one checklist and integrates reviewed commits. Assign independent worktrees when parallel agents are requested. A role is a responsibility that one person or agent can cover.
* **Domain** owns pure activity values and invariants. Keep storage, HTTP and video libraries outside the domain.
* **Application** owns catalogue transactions, owner access, source identity and result isolation. Preserve the legacy snapshot API.
* **Workspace** owns the React workflow, translations, stale request handling and browser checks.
* **Track Library** owns geometry, immutable revisions and validation for both grid and gridless layouts.
* **Verification** compares the working implementation with the baseline and reports unresolved differences independently of implementation claims.

## Three-agent review

For coordinated module work, use these project roles under the existing coordinator. The coordinator records the baseline, scope, file ownership and acceptance criteria once. Give parallel agents separate worktrees. Keep checklist updates, integration, commits and authorized pushes with the coordinator. Agents must not publish changes or delegate further.

1. [ui_reviewer](.codex/agents/ui_reviewer.toml) proposes the interaction and checks the candidate against the driver's workflow. This role is read-only by instruction.
2. [test_verifier](.codex/agents/test_verifier.toml) establishes independent baseline evidence, owns regression tests and reruns them on the candidate.
3. [reuse_engineer](.codex/agents/reuse_engineer.toml) owns the production changes and focused self-checks. Agree on user-visible changes with the coordinator before implementation.

Review and baseline testing can proceed together. Pass findings to the engineer and return the candidate to the reviewers. Resolve failures before closing the item. Report any inconclusive result explicitly.

When a client only supports named tasks, give each task its role name and have it read the matching TOML file. Include the worktree path, baseline, allowed files and expected handoff. If delegation is unavailable, run separate passes and disclose which checks lacked an independent reviewer.

## At each handoff

1. Claim one checklist item with a named owner and record the baseline commit. Agree on shared contracts before editing overlapping files.
2. Implement a coherent change on an independent branch. Preserve local edits and keep each stage in a separate commit.
3. Use `python dev.py changed` for ordinary edits. Inspect `python dev.py changed --base origin/main --plan` for branch scope after committing. Use the [verification checklist](HANDOFF.md#verification-checklist) before integration and release. Report the commands actually run and any gaps. Keep recordings, weights, installers, local data and private captures out of Git.
4. Link the evidence and record remaining risks before marking an item done. Record the recovery path. Return control to the coordinator for integration.
5. Communicate with the user in Chinese. Write code, comments and project documents in English. Merge into main, push, release or update a desktop installation only when the user authorizes that action.
