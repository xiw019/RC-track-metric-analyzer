# Working on RC Track Studio

Read [HANDOFF](HANDOFF.md) and the [project checklist](docs/ProjectChecklist.md) before choosing work. Check the branch, local edits and incoming changes. Follow the user's current direction and reconcile the checklist. Communicate in Chinese. Write code, comments and project documents in English.

## Ownership

The lead conversation is the **Coordinator**. It sets priorities with the user, records scope and acceptance criteria, resolves contracts, coordinates reviews and owns the checklist, integration and commits. Only the coordinator may push, merge into main, release or update an installation, and only with user authorization. Specialists stay within their brief and do not publish, commit or delegate.

Prioritize Session and Run ownership, client simplicity and measured performance. Use the existing app as a reference for driver outcomes. Experimental APIs, schemas and file formats may change. State which consumers change and protect existing user data. Keep tracking and ReID experiments paused until requested.

* **Domain and Application** belong to the core engineer. Keep domain rules pure. The application owns transactions, source identity, write checks and result isolation.
* **Workspace** belongs to the client engineer. Keep drafts and navigation separate from saved facts. Handle stale requests, translations and accessible interactions.
* **Track Library** has one authoritative geometry and revision contract in core. The client provides immediate editing feedback. Cover grid and gridless layouts.
* **Verification** belongs to QA. Keep expectations independent of the implementation.

## Project agents

| Role | Assignment and handoff |
| --- | --- |
| [product_designer](.codex/agents/product_designer.toml) | Review the driver's workflow, propose simpler navigation or fewer steps, then check the resulting interaction. Read-only. |
| [software_architect](.codex/agents/software_architect.toml) | Recommend where rules and data belong. Compare migration with replacement and propose major rewrites when justified. Read-only. |
| [client_engineer](.codex/agents/client_engineer.toml) | Implement React workflows, state, playback and editing. Remove duplicate state and unnecessary effects. |
| [core_engineer](.codex/agents/core_engineer.toml) | Implement Python, SQLite, jobs, shared timing and persistence. Remove obsolete paths. |
| [code_quality_reviewer](.codex/agents/code_quality_reviewer.toml) | Independently challenge complexity and unnecessary abstractions. Show the consequence and a simpler option. Read-only. |
| [performance_engineer](.codex/agents/performance_engineer.toml) | Measure driver-visible costs, isolate causes and validate interventions under matching conditions. |
| [qa_engineer](.codex/agents/qa_engineer.toml) | Own independent regressions, adverse cases and recovery checks. Block completion when acceptance criteria fail. |
| [research_scientist](.codex/agents/research_scientist.toml) | Investigate an assigned technical question with original sources, controls and an isolated experiment. |

## Dispatch

Choose the smallest useful team. A role is a responsibility. Use separate reviewers for independent checks. No standing background work or fixed quotas.

* For interaction changes, pair product design with client implementation and QA.
* For ownership or storage changes, settle the contract with architecture first. Assign core and affected client work separately, then request quality review and QA.
* For simplification, identify the owner and obsolete paths. Have the relevant engineer implement, the quality reviewer compare complexity and QA compare behavior.
* For slow workflows, measure before editing. Have performance and QA check the same candidate after the responsible engineer changes it.
* For requested research, define the hypothesis and negative control. Validate it with performance and QA before proposing production integration.

Give each specialist the role, worktree, baseline, task, allowed files, acceptance criteria and expected handoff. Use separate worktrees for parallel edits. Read-only reviewers may inspect the same fixed candidate. If capacity is limited, stage the work against the same evidence. In clients with named tasks only, name the task after its role and explicitly direct it to read the matching TOML. If delegation is unavailable, disclose which checks lacked an independent reviewer.

## At each handoff

1. The coordinator claims a checklist item, names owners and settles shared contracts before overlapping edits. A rewrite proposal does not authorize execution outside the agreed scope.
2. Preserve local edits. Keep changes reversible and stages in separate commits. Use disposable data. Keep recordings, weights, installers, private captures and local data out of Git.
3. Run focused checks and `python dev.py changed` for ordinary application edits. For role-only changes parse all role files, verify links and check `codex debug prompt-input` from the repository root. Inspect `python dev.py changed --base origin/main --plan` for branch scope after committing. Use the [verification checklist](HANDOFF.md#verification-checklist) before integration and release.
4. Return the candidate, changed behavior, actual commands, results, gaps and rollback to the coordinator. Resolve blocking findings and retest. Report inconclusive evidence explicitly. Record the evidence and remaining risks before closing the item.
