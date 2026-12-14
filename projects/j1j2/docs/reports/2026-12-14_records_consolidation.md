# Records consolidation, four-file scheme (2026-12-14, worker for the FN-lead)

PI approval (verbatim, 2026-12-14): "yes agree go ahead with the four file scheme". Inventory: docs/roadmap/CONSOLIDATION_INVENTORY.md.
Restore lines and old -> new paths: archive/README.md.

## Counts
- Removed (git rm): 25 of the 26 the inventory marks REMOVE. Not removed: .fnlead_digest2.md, because it is untracked and the brief forbids deleting untracked files.
  None of the 25 was modified today, and no CLAUDE.md, hook, skill or tools/*.sh names any of them. One inbound pointer came from PLAN.md: the Angles line naming PLAN_howwework.md. The trimmed PLAN.md points to CLAUDE.md, the outcome of that angle, instead.
- Moved to archive/ (git mv, frozen): 14. AMPLITUDE_LEARNING_LEDGER, CLAUDE_TAKE, DESIGN_scalable_loop_2026-10-13, DISCUSSION_sign_2026-11-08,
  FAILED_ROUTES, FUTURE_ANGLES, HANDOFF_2026-09-29, HANDOFF_2026-10-05, OPEN_ANGLES, PLAN_architecture, PLAN_conceptual, PLAN_results,
  PLAN_signgap, PLAN_tooling.
- Kept in place, with the reason:
  - STORAGE_PROBLEM, PLAN_pfaffian, PLAN_sign, STATUS: excluded by the brief.
  - INNER_VOICE.md: named by ~/.claude/hooks/inner_voice.py.
  - PLAN_writeup.md: named by the paper-q skill, and the angle's state is open.
  - PLAN_ansatz.md (25 inbound references) and RESEARCH_MAP.md (23): above the limit of 15.
  - MESSAGE_BOARD_lead_pfaffian.md: its only live referrer is PLAN_pfaffian.md, which may not be edited, and the pfaffian angle's state is undecided.
- MERGE items, all three left as they are, because none is a verbatim move of a short block into TRIED_IDEAS or handoffs/:
  - docs/audits/2026-12-07_lagged_R1_6x6.md: needs a new TI row written in TI format.
  - docs/theory/2026-11-17_design_talk.md: 129 lines.
  - docs/theory/2026-12-02_cost_scaling_argument.md: its target is ROADMAP.
- Still in the tree: the companion .tsv/.sh/.txt files of the removed cleanup manifests. They were not on the list of 26.

## PLAN.md
- Lines: 789 before, 135 after.
- docs/plan_history/PLAN_full_2026-12-14.md is byte-identical to the old PLAN.md (`cmp` against `git show 8d975d5:projects/j1j2/PLAN.md`: identical).
  Every old line therefore exists verbatim in the history file. 79 nonblank old lines are also kept verbatim in the new PLAN.md.
- Kept verbatim: l.1-2, l.4-23, l.25-26, l.38-43 (+ a "superseded in part" line), l.141-152 (done-definition, D1-D4); from the 12-14 meeting l.433-441 LEAD'S DECISION, l.443-445 REGISTERED, l.458 PI GO, l.464 SIGN ANGLE CLOSED, l.469-470 PI TASK AND TAKEOVER with T1-T4, l.472-473 TAKEOVER STATE with its Scope line; l.536-553 the amp lead's block, unshortened.
- Shortened, one line per item: Queue (all 17 items, plus one line pointing to the history copy for the step backs of 11-10, 11-11, 11-12); Angles (9 lines).
- What we understand, Dead ends, PI messages and Cockpit hold the text the brief prescribes.

## Repointed references: 91
- TRIED_IDEAS -> plan history, 13. Rows 132/136/201/228 and the PL 'Dead ends' pointers (376/621/629) go to PLAN_full_2026-12-14.md. Rows 407/413/555/496/502/590 name sections that exist only in PLAN_full_2026-12-02.md, so they point there.
- Frozen-file paths prefixed with archive/, 77: TRIED_IDEAS 67, PLAN.md 4, README 3, RESEARCH_MAP 2, draft_sign 1.
- README: the AMPLITUDE_HANDOFF_API row is marked as removed, with its restore line, 1.

## Commits and pushes
- Phase 0, 8d975d5 "roadmap, theory items 61-66, reviews (before consolidation)", 48 files. Pushed to origin/main as a fast-forward.
  ~/Chatty does not exist on this account. The main checkout is /project/theorie/a/A.Otaifi/Chatty (branch main, untracked files only), and it was fast-forwarded to 8d975d5.
- Phase 1, 10a4607 "remove superseded files (four-file scheme)".
- Phase 2, 908ae65 "PLAN.md holds only what is current; history in docs/plan_history".
- Phase 3: the commit "freeze closed files under archive/", which carries this report. Its push result is recorded in the delta_today.md line of this worker.

## Verification
- Method: a grep of every *.md path named in PLAN, TRIED_IDEAS, FOUNDATIONS, README, RESEARCH_MAP, ROADMAP and draft_*. Each path was resolved against the project root, the file's own folder and ../../. The same files were also searched for the bare names of the removed and moved files.
- Bare names of moved files: none left in the repointed files.
- Pointers this consolidation left broken: none. The only hit on a removed file is the README row, deliberately marked "removed".
- Unresolved paths that predate this work: 23 in TRIED_IDEAS, 3 in PLAN.md, 3 in RESEARCH_MAP, 5 in the drafts. Almost all are short forms such as "resting_energy.md", "ROADMAP.md" or "amp_design/...". Two exceptions:
  - TI's HANDOFF_2026-10-19.md is a known broken pointer.
  - PLAN's docs/theory/astra_loop_principle_20261214/ANSWER.md is pending.
- TI pointers left unchanged, because no history copy holds the section: row 134 'PLAN.md "Test 1"' and row 139 'PLAN.md Goal; Section I'. Both refer to October PLAN versions, which exist only in git.
- TI rows 129, 137, 227 and 238 name "PLAN.md" with no section. They were not changed.
- Pointers to moved or removed files remain in files the brief excludes from repointing (listed in archive/README.md): STATUS, PLAN_pfaffian, PLAN_sign, PLAN_writeup; delta_today and the plan_history copies; results/, angles/, handoffs/, proposals/, reviews/, docs/.

## Deliberately not done
- Did not touch ansatz/, runs/, results/, .fnlead_digest*, any CLAUDE.md, skill or hook, or STORAGE_PROBLEM, STATUS, PLAN_sign, PLAN_pfaffian, LESSONS, FOUNDATIONS and resting_energy (beyond the phase-0 commit).
- delta_today.md was not rotated.
- Not committed in phase 0, because the brief does not list them: docs/theory/item46_toy/ and docs/theory/review_items*_scripts/.
- Did not decide:
  - whether the pfaffian and write-up angles are closed;
  - CLAUDE.md point 7, which still names PLAN 'What we understand'; that section now points to ROADMAP;
  - point 9, the paper-check skill and the inner_voice hook, which still name STORAGE_PROBLEM 'CURRENT'.
