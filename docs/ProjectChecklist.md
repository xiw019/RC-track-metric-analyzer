# Activity workspace delivery checklist

**Coordinator** owns this list. A checked box means verified in the integrated tree. Record the relevant commit, test and remaining caveat under Evidence. The working plan is [Sessions and Runs](SessionPlan.md). The [Digital Track design](DigitalTrack.md) separates catalogue work from mapping experiments.

## P0 · Event, Session and Run

* [ ] **Domain · S1** Create a Session without an Event, map or media. Preserve identity through rename and Run reorder.
* [ ] **Domain · S1** Cover split and shared clips, unknown synchronization, several cameras and local lap numbers.
* [ ] **Application · S2** Persist optional Events, Sessions, Runs and source links. Reopen after restart. Isolate owners and reject stale writes.
* [ ] **Application · S2** Verify interrupted transactions, explicit adoption, duplicate links, unavailable recordings and unchanged historical ZIP files.
* [ ] **Application · S3** Track independent intervals in one recording. Protect the previous result on cancellation and avoid sharing mutable calibration or result files.
* [ ] **Workspace · S3** Create, edit and reopen an activity. Link a recording to a Run, open the existing editor and return. Verify both languages and old quick import.
* [ ] **Verification** Check the integrated tree with unit, API, production build, Chrome and private CPU regression evidence.

## P1 · Digital Track data foundation

* [ ] **Track Library** Create a Track and Layout, publish a revision and keep earlier geometry readable.
* [ ] **Track Library** Validate metric geometry for Mini Z and a circuit without a grid. Keep tile spacing optional.
* [ ] **Application** Pin an owner scoped published revision to an activity. Reject an unknown revision.
* [ ] **Workspace** Select a saved revision or start with a venue name. Exercise the library in the browser.

## Later work

* [ ] **Mapping** Review geometry in a map editor and support photo inputs.
* [ ] **Registration** Establish manual alignment, independent measurements and an ambiguity benchmark before automatic acceptance.
* [ ] **Analysis** Compare compatible Runs on a common path. Preserve the distinction between travel distance and reference distance.
* [ ] **Engine** Review tracker adapters separately from activity and map changes.

## Evidence

The starting checkout is `f349167`. Record new runs here as each stage closes.
