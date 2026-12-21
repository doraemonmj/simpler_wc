# PR hardware test commands

On an open PR targeting this repository's `main`, post one command:

| Command | Hardware tests | Aggregate check |
| ------- | -------------- | --------------- |
| `/run a3-network1` or `/run-a3-network1` | Daily's A3 two-machine Network1 suite | `ci/run/a3-network1` |

A5 UT and onboard scene tests run in automatic PR CI on affected changes.
The A5 comment command is disabled. Its UT and onboard workflows share
the same revision checks as Network1 when called from the command workflow.
Automatic PR CI uses the merge from its own event. Daily uses the revision
selected for that run. Neither passes a command PR number to the test jobs.

Surrounding whitespace is accepted. Only maintainers and admins can
admit hardware work. The optional `recover <request-id>` suffix targets one
pending request. Edited comments and unrecognized arguments do not admit tests. A substring prefilter may start the small hosted router when
someone quotes an alias; the Python controller checks the complete command
before any dispatch or status write.

## Execution and feedback

Network1 tests the same merge commit as automatic PR CI for the current
PR revision. A clean advance of `main` leaves that checkout unchanged.
The result covers the recorded merge. To test a newer base, update the PR
branch and request Network1 again after automatic CI starts.

1. `ci-command.yml` checks permission and the open PR. It selects the newest
   matching `ci.yml` pull request run for the PR number, source repository and
   head SHA. GitHub's metadata for the first attempt of that run identifies
   the merge that the change detector passes to the test jobs. The controller
   verifies the parents and pins the run ID, head, base and merge before queueing.
   If a newer candidate is missing its merge metadata, the controller waits
   up to a minute. It skips runs known to belong to other PRs. A pending
   candidate for this revision prevents reuse of an older automatic CI run.
   If no snapshot is available, check automatic CI approval and availability
   before retrying. The command never falls back to testing the head alone.
2. It writes a pending request marker on the admitted head before dispatching
   the selected workflow from trusted `main`, then binds the returned run ID before
   releasing the queue. A failed pending write prevents dispatch.
   If GitHub rejects the dispatch, the request's check reports failure and links
   to the command logs. If the response is lost, the controller looks up that
   request and leaves its marker available for reconciliation.
3. The Network1 workflow verifies the dispatch and the original snapshot.
   When `main` has advanced, the controller checks the PR head against the
   live tip with Git in a temporary repository. A conflict
   blocks the request even when the original merge still exists. Resolve
   conflicts and post a new command. If the check itself fails, retry once
   the service is available. The check never changes the tested commit.
   The workflow calls `_st-network1.yml` with platform `a2a3` on the Daily
   runner pool. Before checking out the test merge, the runner rechecks the
   PR state, target and head. If `main` moved during queueing, it repeats the
   Git conflict check against the new tip. The two-machine suite must pass.
4. `ci-command-status.yml` publishes the selected command’s aggregate check.
   `ci-command-progress.yml` directly mirrors suite progress under
   `ci/run/<command> / <suite>` with job-log links. Skipped and neutral suites report an error with the original conclusion.
   Both checks are optional for merging.

Progress appears in PR Checks. Command validation/dispatch failures receive a
comment with the reason and command-log link. There is no separate running
comment to maintain. The hardware run summary links to automatic CI and
records the head, base and tested merge. Its title includes the PR number,
head, base, automatic CI run ID and command request ID.

Repeated commands reuse a running or passing run for the same PR, head and
automatic CI snapshot. A successful finalizer can be reused while its check
is still pending. During rollout, a run started without the automatic CI
run ID can still report its result. A new command cannot verify that older
run's snapshot and may queue another test for the same head. Let existing
runs finish before requesting tests again to avoid duplicate work.

A repeated comment with an unbound request looks up the original request ID before requesting hardware.
If GitHub has not indexed the run, an ordinary comment keeps its request pending.
If the original command has finished and no run can be found, copy the recovery command
from the failure message, for example `/run a3-network1 recover 900-1`.
Recovery uses the original pending request's CI run ID, even if a newer
run exists. If an accepted run appears late, only a run with a recorded
binding may start hardware.

A push or force-push to a different head invalidates queued requests for
the old head. Post a new command for the updated PR. Closed, merged and
retargeted PRs cannot start tests. Advancing `main` does not cancel a test
already in progress. A failed run can be requested again. Native failed-job
reruns preserve earlier successful dependencies. A full native test rerun
rechecks the original inputs. Re-running comment admission is disabled.
Hardware jobs for the same PR and suite queue across revisions and reruns.
Retrying an older run leaves newer tests running.

## Ownership and recovery

Command admission, hardware preparation and aggregate publication use the same short writer queue.
Progress has a separate queue, so a long monitor cannot block admission or
final aggregate publication. The queue keys use command plus head SHA because
commit statuses are shared by every PR pointing to that commit. The latest
admitted request owns the shared statuses; each run retains its own tested
merge and logs.

A pending marker and its bound run/attempt protect against an older publisher,
including when run searches lag or the final aggregate write fails. Publishers
verify source workflow, repository, default branch and run identity. They read
Actions job metadata rather than PR files, comments or artifacts. Status URLs
and request markers locate the owner; verified workflow metadata establishes
its identity. A manual run must pass the authorization step before taking over
the aggregate or suite statuses. If metadata lookup fails, only a run with
a matching status binding can report a failure. Otherwise the current status
is preserved for reconciliation.

Each suite records its source workflow, run number and attempt. The current aggregate owner
can replace an older result even after its source run is deleted, using the recorded workflow
sequence or a suite status that predates the current run. If ownership or order is uncertain,
the monitor preserves the suite while it checks the source.

Progress rereads persisted statuses after API failures, including a write whose
response was lost. It retries five times with exponential backoff, shares a
500-request/hour polling budget, reserves 200 API requests for aggregate writers,
and waits for quota reset when capacity is insufficient. The watch window is
five hours; an `always()` notification requests final aggregate reconciliation
on exit. Metadata pagination fails closed at its documented API bounds.

To recover without running hardware tests again, manually dispatch
**CI Command Status** on `main` with the command and its existing `run_id`. Dispatch
**CI Command Progress** with the same inputs to resume suite visibility for the current attempt. The
finalizer explicitly notifies both workflows because `GITHUB_TOKEN` dispatches
may not emit downstream `workflow_run` events reliably.

## Source and adaptation

The Python helpers and command/status/progress workflow structure are adapted
from [PyPTO commit c84b5866](https://github.com/hw-native-sys/pypto/tree/c84b5866b7cbc11b8bdfd35a15f7368a8a3f1f3d/.github).
The shared API, ownership, rerun reconstruction, routing, publication and polling
contracts retain that implementation and its regression tests. A5 adaptations
are its maintain/admin permission policy, workflow/job names, pinned test merge,
status labels and the commit-wide ownership key. PyPTO's lint prerequisite and
branch-distance gate are not A5 policy.

`.github/ci-commands.json` supplies aliases, workflow names, required suites and
status labels. A new command adds its profile and workflow calls while sharing
`ci_control.py` and `ci_progress.py`; its admission policy must be explicit.
Control jobs and command-triggered hardware jobs load the validation helper
from `github.workflow_sha`. Each hardware job checks the PR after leaving
its runner queue, including on failed-job reruns that reuse a successful
`prepare`. The runner token has read-only access. The test steps use the
validated merge checkout.

## Runner requirements for command checks

- The check runs with `python3 -I` before virtual environment setup and
  requires Python 3.8 or newer. Individual test suites can require a newer
  Python version.
- Use Git 2.33 or newer with the `ort` merge strategy. Git 2.38 and newer
  support [merge-tree --write-tree](https://git-scm.com/docs/git-merge-tree/2.38.0).
  Runners without this option use [merge --no-commit --no-ff](https://git-scm.com/docs/git-merge/2.33.0)
  with `ort`, a disposable index and a sparse working tree. Hooks and
  configured filters are disabled. The check never runs PR code.
- Allow HTTPS access to `api.github.com` and `github.com`. The runner must
  read PRs and the main ref, fetch both commits by SHA from the base
  repository and deepen shallow history when needed. Check proxy support
  for filtered fetches and subsequent blob downloads.
- Existing HTTP, HTTPS and no-proxy environment variables take priority.
  Network1 fills missing values from local `NETWORK1_*` or `POD_*` proxy
  settings in the runner environment or machine file. These defaults apply
  only to the check and its Git processes. Peer settings are ignored.
  Configure the A5 runner service with its standard proxy variables.

The workflows and their helpers must exist on `main` before comment
commands can use this protocol. Local mocked-API tests validate control logic;
end-to-end delivery and hosted token permissions still need validation after
deployment.
