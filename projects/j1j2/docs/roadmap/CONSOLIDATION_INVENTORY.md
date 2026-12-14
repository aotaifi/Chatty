# Consolidation inventory, j1j2 markdown records (2026-12-14, read-only worker)

Inventory stage only (consolidate-project skill, section 1). Nothing was moved, edited, committed or deleted. The actions below are proposals for the FN-lead's decision.
Target scheme (PI 2026-12-14 12:07, PLAN.md item (28)): ROADMAP (understanding) / PLAN (current only, ~150 lines) / TRIED_IDEAS (one row per idea) / delta_today (log); kept as they are: CLAUDE.md, LEARNER, FOUNDATIONS, LESSONS, README, handoffs/, docs/reports/, docs/theory/2026-11-26_resting_energy.md.

**How the columns were made.**
- *Lines:* `wc -l`.
- *Last:* the last commit date (`git log`, branch HEAD of the Chatty-organize worktree). `mod` means the file has uncommitted changes, with its mtime. `untr` means the file is untracked: git cannot restore it, so commit it before any move or removal.
- *Refs:* the number of other files in the project (*.md, *.py, *.sh; 2025 files) that contain the file name, followed by the two most important referrers (rule and plan files first). Generic names were counted by their full path.
- *Mandate:* `proj` is the project CLAUDE.md, `root` is /project/theorie/a/A.Otaifi/CLAUDE.md, `ext` is /project/theorie/a/A.Otaifi/j1j2/CLAUDE.md (the project's entry-point file, which also names files), and `skill`/`hook` mean a file under ~/.claude names it.
- *TI rows:* the number of TRIED_IDEAS.md table rows whose pointer names the file. `SP` is the abbreviation TRIED_IDEAS uses for STORAGE_PROBLEM.md.

**What the actions mean.**
- **FREEZE** means no further edits. The file is archived, and every pointer to it must stay valid. In this inventory "(in place)" means: do not move the file.
- **REMOVE** means `git rm`, plus a restore line in archive/README.md.

**Conflict with the skill:** the consolidate-project skill (PI 2026-12-07) says that superseded files leave the tree and that archive/ holds only README.md. The lead's scheme (PI 2026-12-14) adds FREEZE for cited files. The newer PI decision is assumed here. The lead should say which rule wins for cited files.

## Top level (41 files incl. 2 hidden)

| path | lines | last | what it is | owner | refs (n; top two) | mandate | action | risk |
|---|---|---|---|---|---|---|---|---|
| .fnlead_digest.md | 233 | untr, 12-14 12:17 | digest of FN-lead's live wait_actionable (pid 2264843) | FN-lead (tool) | 1; delta_today | - | KEEP (add to .gitignore) | live: written by a running wait today |
| .fnlead_digest2.md | 3 | untr, 12-09 | stale second digest, one line of 12-09 | FN-lead (tool) | 0 | - | REMOVE | untracked, so no git copy; 3 lines, content also in delta_today 12-09 |
| AMPLITUDE_HANDOFF_API.md | 42 | 10-03 | Oct interface spec for a callable FN amplitude | unknown (Oct loop) | 4; README, STATUS | - | REMOVE | README row to delete; STATUS (frozen) keeps a dead mention |
| AMPLITUDE_LEARNING_LEDGER.md | 43 | 10-27 | Oct ledger of amplitude-learning attempts | FN-lead (Oct) | 9; TRIED_IDEAS, delta | - | FREEZE | 2 TI rows point here |
| CLAUDE.md | 194 | 12-08 | PI-lead agreement, research rules | PI + FN-lead | 33; PLAN, TRIED | root, ext | KEEP | point 7 names PLAN 'What we understand' and point 9 names STORAGE_PROBLEM 'CURRENT' as the account: both need rewording (see the conflicts section below) |
| CLAUDE_TAKE.md | 85 | 10-27 | Oct opinion log "Claude's take" | FN-lead (Oct) | 12; TRIED, consolidation_11-12 | - | FREEZE | 13 TI rows |
| DESIGN_scalable_loop_2026-10-13.md | 516 | 10-20 | Oct design of a size-consistent loop, never run | Opus design partner (retired) | 12; TRIED, consolidation_11-12 | - | FREEZE | 1 TI row; PLAN Dead ends cites `:504` by line |
| DISCUSSION_sign_2026-11-08.md | 147 | 11-11 | sign discussion with the PI, points P1-P8 | sign lead | 4; PLAN_sign, delta | - | FREEZE (with PLAN_sign) | draft_sign.md uses it as source "D" |
| FAILED_ROUTES.md | 14 | 10-27 | Oct list of failed routes | FN-lead (Oct) | 11; TRIED, README | - | FREEZE | 6 TI rows; the content itself is already in TI |
| FOUNDATIONS.md | 14 | mod, 12-09 | non-obvious claims with sources | FN-lead | 12; CLAUDE, PLAN | proj | KEEP | uncommitted edit since 12-09 |
| FUTURE_ANGLES.md | 11 | 10-27 | Oct PI ideas (bad start etc.), marked DONE | PI/FN-lead | 5; TRIED, consolidation_11-12 | - | FREEZE | 2 TI rows |
| HANDOFF_2026-09-29.md | 24 | 10-03 | old-style handoff | FN-lead (Sep) | 3; TRIED, consolidation | - | FREEZE | 1 TI row |
| HANDOFF_2026-10-05.md | 62 | 10-27 | old-style handoff | FN-lead (Oct) | 4; TRIED, consolidation | - | FREEZE | 2 TI rows |
| HANDOFF_2026-10-07.md | 27 | 10-07 | old-style handoff | FN-lead (Oct) | 1; consolidation_11-12 | - | REMOVE | none: the only referrer is the old inventory, itself removed |
| HANDOFF_2026-10-12.md | 25 | 10-25 | old-style handoff | FN-lead (Oct) | 1; consolidation_11-12 | - | REMOVE | none (as above) |
| HANDOFF_2026-10-21.md | 27 | 10-21 | old-style handoff | FN-lead (Oct) | 1; consolidation_11-12 | - | REMOVE | none (as above) |
| INNER_VOICE.md | 67 | 11-23 | spec of the Stop hook ~/.claude/hooks/inner_voice.py | PI / FN-lead | 2; delta, plan_history | hook docstring | FREEZE after the hook is repointed | the hook is live and its text tells the lead to write into STORAGE_PROBLEM 'CURRENT' |
| LEARNER.md | 31 | 11-17 | PI's learner profile for j1j2 | PI | 1; delta | skill (tutor, paper-q, explain) | KEEP | - |
| LESSONS.md | 63 | 11-16 | shared lessons by topic | all leads | 10; CLAUDE, PLAN_sign | proj | KEEP | no new row since 11-16 |
| MESSAGE_BOARD_lead_pfaffian.md | 255 | 11-16 | lead<->pfaffian message archive (closed 11-17) | FN-lead + pfaffian angle | 3; PLAN_pfaffian, delta | - | FREEZE (with PLAN_pfaffian) | PLAN_pfaffian points here |
| MESSAGE_BOARD_lead_writeup.md | 13 | 11-15 | 5-line message board, archived 11-17 | write-up angle | 2; delta, PLAN_writeup | - | REMOVE | PLAN_writeup (frozen) keeps a dead mention |
| OPEN_ANGLES.md | 40 | 10-27 | Oct parked side threads | FN-lead (Oct) | 5; TRIED, README | - | FREEZE | 6 TI rows |
| PLAN.md | 785 | mod, 12-14 12:16 | plan: 1/5 current, 4/5 history (see (1)) | FN-lead (+ amp lead block l.532-550) | 86; CLAUDE, ROADMAP | root, proj, ext | KEEP, trim to ~150 | 10 TI rows cite PLAN.md sections (Dead ends, "Test 1", "Running", "Goal; Section I"), so repoint them to the archive copy; written today |
| PLAN_ansatz.md | 554 | 10-27 | closed ansatz angle plan | ansatz angle (closed 10-27) | 30; TRIED, STORAGE | - | FREEZE | 16 TI rows |
| PLAN_architecture.md | 99 | 11-09 | closed architecture angle plan | architecture angle (closed 11-09) | 7; PLAN, TRIED | - | FREEZE | 5 TI rows (AR1-AR4) |
| PLAN_cleanup.md | 31 | 12-01 | cleanup angle plan, done 12-01 | cleanup angle | 0 | - | REMOVE | none; the manifests and delta hold the result |
| PLAN_conceptual.md | 32 | 10-22 | conceptual angle plan, archived | conceptual angle | 3; TRIED, consolidation | - | FREEZE | 1 TI row |
| PLAN_howwework.md | 24 | 10-28 | closed how-we-work angle; its outcome is CLAUDE.md | Fable how-we-work angle | 4; PLAN (Angles), consolidation | - | REMOVE | the PLAN Angles line goes in the trim anyway |
| PLAN_pfaffian.md | 2826 | 11-17 | pfaffian (network-expert) angle plan, silent since 11-17 | pfaffian angle | 184; PLAN, TRIED | root §0 only if the angle is open | FREEZE | 32 TI rows; the angle was never formally closed (PLAN Angles still says "RUNNING Test D") |
| PLAN_results.md | 55 | 12-08 | results-audit angle plan; the report is in docs/reports | results angle | 4; PLAN, handoff 12-01 | - | FREEZE | handoffs/2026-12-01 names it as "Plan:" |
| PLAN_sign.md | 2857 | mod, 12-14 12:11 | sign-storage angle plan; CLOSED today, frozen header already written | sign lead | 29; PLAN, TRIED | - | FREEZE (in place or archive) | 24-25 TI rows; ROADMAP cites it via draft_sign.md; edited today by FN-lead |
| PLAN_signgap.md | 79 | 10-29 | closed sign-gap angle (KILL) | sign-gap angle | 5; PLAN, TRIED | - | FREEZE | 1 TI row |
| PLAN_tooling.md | 139 | 11-26 | closed tooling angle (reuse no library) | tooling angle | 7; PLAN, delta | - | FREEZE | PLAN Queue "competitor bar" line cites it; handoff 11-03-tooling covers it |
| PLAN_workflow.md | 14 | 11-12 | workflow-review angle stub | workflow angle | 3; delta, workflow_review | - | REMOVE | none |
| PLAN_writeup.md | 33 | 11-17 | write-up angle plan, silent since 11-17 | write-up angle | 2; PLAN, plan_history | root §0 only if open | FREEZE | angle never formally closed; check with the PI |
| README.md | 63 | 11-30 | project index, Oct-era table | FN-lead | 79; PLAN, TRIED | - | KEEP, repoint its table | it sends readers to STATUS.md as the "log" and to FAILED_ROUTES/OPEN_ANGLES/AMPLITUDE_HANDOFF_API |
| RESEARCH_MAP.md | 222 | 10-27 | Oct one-page research map | FN-lead (Oct) | 26; PLAN (header), TRIED | - | FREEZE | 31 TI rows; PLAN.md line 1 names it as history |
| STATUS.md | 959 | 10-27 | Sep-Oct research log | FN-lead (Sep-Oct) | 22; PLAN, TRIED | - | FREEZE | 17 TI rows |
| STORAGE_PROBLEM.md | 3941 | 12-08 | storage account 10-27..12-08, blocks by FN-lead (205 mentions) and amp lead (28) | FN-lead + amp lead | 112; CLAUDE, PLAN | proj, ext, skill (paper-check), hook (inner_voice) | FREEZE (in place, never move) | 190 TI rows (SP) plus line-number pointers ("STORAGE l.3602"), so any edit shifts them; rule files still send new blocks here |
| TRIED_IDEAS.md | 631 | mod, 12-13 | index of every tried idea | FN-lead (all add rows) | 48; CLAUDE, PLAN | proj, ext, skill (paper-check) | KEEP | uncommitted edit 12-13; one broken pointer HANDOFF_2026-10-19 (file does not exist) |
| delta_today.md | 4519 | mod, 12-14 12:16 | append-only log (Oct 531, Nov 2655, Dec 1236 dated lines) | all | 146; CLAUDE, PLAN | root, proj, ext | KEEP; rotate Oct+Nov to delta/2026-10.md, delta/2026-11.md only after the running test ends | written today by FN-lead, amp lead, ws8_watch.sh, job_finish.sh; read by wait_actionable |

## docs/ (61 files)

| path | lines | last | what it is | owner | refs (n; top two) | mandate | action | risk |
|---|---|---|---|---|---|---|---|---|
| docs/audit_gpu_2026-11-09_16.md | 157 | 11-16 | independent GPU-use audit | auditor worker | 2; LESSONS, delta | - | FREEZE (in place) | LESSONS cites it |
| docs/audits/2026-11-30_tried_ideas_gaps.md | 35 | 11-30 | gaps found when building TI sections L/M | worker for FN-lead | 2; delta, PLAN_results | - | REMOVE | check first that contradictions C-A..C-H are in TI 'Contradictions' |
| docs/audits/2026-12-02_goal_parts_existing_data.md | 88 | 12-04 | what records answer for G1-G3, equal-cost curve | amp lead | 4; PLAN, delta | - | FREEZE (in place) | PLAN THE GOAL and ROADMAP st. 11 rest on it |
| docs/audits/2026-12-07_copy_loss_law_6x6_records.md | 64 | 12-07 | copy-loss law vs 6x6 records (11 of 14) | worker for FN-lead | 5; PLAN, delta | - | FREEZE (in place) | ROADMAP contradiction 6 rests on it |
| docs/audits/2026-12-07_lagged_R1_6x6.md | 12 | 12-08 | lagged R1 PASS, N_3 0.3574e-6, job 18508671 | amp lead's worker | 0 | - | MERGE INTO TRIED_IDEAS (one row: verdict, N_3, job, path), then REMOVE | the result otherwise lives only in PLAN l.175, which the trim drops |
| docs/audits/2026-12-07_L_eff_6x6.md | 41 | 12-08 | how much copy loss one exact refinement recovers | amp lead's worker | 2; delta, D3 design | - | FREEZE (in place) | D3 design cites it |
| docs/cleanup_manifest_2026-10-29.md | 13 | 10-29 | cleanup manifest, nothing deletable | FN-lead | 1; delta | root §8 (CLEANUP_ACTIONS.md, not these) | REMOVE | none |
| docs/cleanup_manifest_2026-11-03.md | 14 | 11-03 | cleanup manifest (executed) | FN-lead | 1; delta | - | REMOVE | none |
| docs/cleanup_manifest_2026-11-16.md | 13 | 11-16 | /project room cleanup (executed) | FN-lead | 3; PLAN_pfaffian, delta | - | REMOVE | dead mention in frozen PLAN_pfaffian |
| docs/cleanup_manifest_2026-11-24.md | 21 | 11-24 | cleanup manifest (executed) | FN-lead | 1; delta | - | REMOVE | none |
| docs/cleanup_manifest_2026-11-28.md | 31 | 11-28 | cleanup manifest (executed) | FN-lead | 2; delta, handoff 11-29 | - | REMOVE | a kept handoff (11-29) mentions it |
| docs/cleanup_manifest_2026-11-28_amp.md | 9 | 11-28 | amp lead consol_6x6 manifest | amp lead | 1; manifest 11-28 | - | REMOVE | none |
| docs/cleanup_manifest_2026-12-01_amp_cleanup.md | 51 | 12-01 | amp lead run-data manifest (executed, deleted list exists) | cleanup angle | 2; PLAN_cleanup, run .sh | - | REMOVE | its cleanup_run_*.sh/.tsv/.txt companions should go together |
| docs/cleanup_manifest_2026-12-01b_lead_verdicts.md | 25 | 12-01 | manifest B (executed: cleanup_deleted_2026-12-01b.txt exists) | cleanup angle | 2; PLAN_cleanup, run .sh | - | REMOVE | as above |
| docs/cleanup_manifest_2026-12-09.md | 18 | 12-09 | amp lead manifest, nothing deletable (delta 12-09 18:09) | amp lead | 2; delta, .fnlead_digest | - | REMOVE | next /cleanup rescans anyway |
| docs/cleanup_manifest_sign_2026-11-28.md | 12 | 11-28 | sign angle's own-dir manifest | sign lead | 3; delta, manifest 11-28 | - | REMOVE | none |
| docs/consolidation_2026-11-12.md | 139 | 12-02 | previous consolidation inventory | worker for FN-lead | 3; delta, workflow_review | - | REMOVE (superseded by this file) | it is the only referrer of the Oct handoffs |
| docs/designs/2026-12-03_equal_cost_and_G3_design.md | 67 | 12-03 | equal-cost + G3 design, cost, dates | amp lead | 4; PLAN, STORAGE | - | FREEZE (in place) | amp lead's file |
| docs/designs/2026-12-04_10x10_stored_round_design.md | 90 | 12-04 | 10x10 one stored round design (approved, not run) | amp lead | 3; PLAN, delta | - | FREEZE (in place) | D4 still open: Queue line points here |
| docs/designs/2026-12-07_D3_equal_cost_8x8.md | 82 | 12-08 | D3 equal-cost design (approved 12-08, never run) | amp lead | 5; PLAN, delta | - | FREEZE (in place) | D3 is part of the adopted done-definition |
| docs/designs/2026-12-07_poor_start_stored_loop.md | 57 | 12-08 | D1 poor-start stored loop design | amp lead | 6; PLAN, STORAGE | - | FREEZE (in place) | - |
| docs/designs/2026-12-08_bad_sign_start_8x8.md | 46 | 12-08 | bad-sign+bad-amplitude start design | amp lead | 10; PLAN, delta | - | FREEZE (in place) | - |
| docs/ingest_2606.02794.md | 75 | 11-13 | worker ingest report, Rende scaling laws | worker | 2; delta, MESSAGE_BOARD_pfaffian | - | REMOVE | content is in the second-brain wiki |
| docs/plan_history/PLAN_full_2026-12-02.md | 969 | 12-02 | verbatim PLAN before the 12-02 trim | FN-lead | 3; PLAN, delta | - | FREEZE (in place); new trim goes beside it as PLAN_full_2026-12-14.md | PLAN header points here |
| docs/reports/2026-10-26_l8_loop_round_8x8.md | 27 | 10-26 | settled report L8 | FN-lead | 11; TRIED, README | root §8 | KEEP | - |
| docs/reports/2026-10-27_local_product_krylov.md | 23 | 10-27 | settled report LP | FN-lead | 5; PLAN, TRIED | root §8 | KEEP | - |
| docs/reports/2026-10-31_label_free_loop_6x6.md | 75 | 11-01 | settled report | pfaffian angle | 7; STORAGE, handoff | root §8 | KEEP | - |
| docs/reports/2026-11-03_addon_10x10_vit_fn.md | 17 | 11-03 | settled report, add-on test A | FN-lead | 4; delta, consolidation | root §8 | KEEP | - |
| docs/reports/2026-11-04_sampled_storage_v.md | 21 | 11-04 | settled report, Test V | pfaffian angle | 2; delta, consolidation | root §8 | KEEP | - |
| docs/reports/2026-11-12_stored_sign_loop_vs_sr.md | 14 | 11-12 | settled report, A50 | sign lead | 8; TRIED, STORAGE | root §8 | KEEP | - |
| docs/reports/2026-11-15_r1prime_grade_8x8.md | 11 | 11-15 | settled report, R1' grade | pfaffian angle | 5; delta, MESSAGE_BOARD | root §8 | KEEP | - |
| docs/reports/2026-12-01_what_we_can_report.md | 54 | 12-01 | results-audit report | results angle | 6; PLAN, PLAN_results | root §8 | KEEP | - |
| docs/reviews/2026-11-17_anthropic_feedback_opus_grinding.md | 54 | 12-02 | product feedback text about Opus grinding | PI (written for the PI) | 0 | - | FREEZE, PI's call | could not judge whether the PI still wants it |
| docs/reviews/2026-11-17_drift_audit.md | 189 | 12-02 | independent drift audit of the lead | auditor (Opus) | 2; STORAGE, BRIEF | - | FREEZE (in place) | STORAGE cites it |
| docs/reviews/BRIEF_drift_audit.md | 45 | 12-02 | paste-in brief for that audit | FN-lead/PI | 0 | - | REMOVE | none |
| docs/roadmap/CHECK_roadmap.md | 105 | untr, 12-14 11:15 | independent check of ROADMAP v1 | checker worker | 3; ROADMAP, delta | - | FREEZE (in place) | ROADMAP cites it as evidence; commit first |
| docs/roadmap/ROADMAP.md | 119 | untr, 12-14 11:17 | the understanding, by condition (v2) | FN-lead | 6; PLAN, PLAN_sign | (PLAN, PI 12-14) | KEEP | untracked: commit first; not yet named in CLAUDE.md |
| docs/roadmap/draft_copy.md | 97 | untr, 12-14 11:10 | evidence draft: copy | FN-lead | 4; ROADMAP, delta | - | FREEZE (in place) | ROADMAP's evidence; commit first |
| docs/roadmap/draft_goal.md | 83 | untr, 12-14 11:10 | evidence draft: goal | worker | 4; ROADMAP, delta | - | FREEZE (in place) | as above |
| docs/roadmap/draft_sign.md | 92 | untr, 12-14 11:09 | evidence draft: sign | worker | 3; ROADMAP, delta | - | FREEZE (in place) | as above |
| docs/theory/2026-11-17_design_talk.md | 129 | 11-30 | design talk PI + partner, CLOSED 11-18 | PI + discussion partner | 0 | - | MERGE INTO TRIED_IDEAS (one row: walker-likelihood labels, closed 11-18, cause), then REMOVE | check that TI has no such row already |
| docs/theory/2026-11-17_loop_convergence.md | 297 | 11-17 | does design-B loop converge (paper + toys) | worker for FN-lead | 3; delta, plan_history | - | FREEZE (in place) | ROADMAP st. 1 rests partly on it |
| docs/theory/2026-11-17_next_method_proposal.md | 49 | 11-17 | next storage method proposal v2 | FN-lead | 3; STORAGE, handoff | - | FREEZE (in place) | - |
| docs/theory/2026-11-26_literature_sign_copy.md | 59 | 11-26 | literature: why spins-only CNN underfits the sign | worker for sign lead | 2; PLAN_sign, delta | - | FREEZE (in place) | - |
| docs/theory/2026-11-26_resting_energy.md | 2695 | mod, 12-14 12:11 | the current theory account, items 1-65e | FN-lead | 30; PLAN, TRIED | (PI 12-14) | KEEP | written today (item 65e); 35 TI rows (RE) |
| docs/theory/2026-11-27_literature_gated_sign.md | 22 | 11-27 | literature for the gated sign (not re-read) | subagent | 1; delta | - | REMOVE | sign angle closed; gated sign killed (Gchi) |
| docs/theory/2026-12-02_cost_scaling_argument.md | 56 | 12-02 | cost-scaling argument, status NOT DONE | FN-lead | 3; PLAN, delta | - | MERGE INTO ROADMAP (open question 1: the three legs and the 'gains where training has flattened' conjecture), then FREEZE | PLAN THE GOAL cites it |
| docs/theory/2026-12-08_copy_causes_map.md | 180 | untr, 12-08 | map of every recorded copy cause and remedy | worker (Opus) | 6; delta, .fnlead_digest | - | FREEZE (in place) | draft_copy is built on it; untracked: commit first |
| docs/theory/REVIEW_item65_2026-12-14.md | 100 | untr, 12-14 11:39 | blind review of item 65 (running test's prediction) | reviewer worker | 3; delta, .fnlead_digest | - | KEEP until the test ends | belongs to the running test; commit first |
| docs/theory/REVIEW_items37-43_2026-12-09.md | 130 | untr, 12-09 | adversarial review items 37-43 | reviewer worker | 5; PLAN, delta | - | FREEZE (in place) | commit first |
| docs/theory/REVIEW_items46-47_2026-12-09.md | 121 | untr, 12-09 | adversarial review items 46-47 | reviewer worker | 4; delta, .fnlead_digest | - | FREEZE (in place) | commit first |
| docs/theory/REVIEW_items50-52_2026-12-09.md | 85 | untr, 12-09 | adversarial review items 50-52 | reviewer worker | 5; PLAN, delta | - | FREEZE (in place) | commit first |
| docs/theory/astra_copyfail_20261211/ANSWER_alternatives.md | 444 | untr, 12-11 | Astra: alternatives to repeated copying | Astra | 7; PLAN, TRIED | - | FREEZE (in place) | commit first |
| docs/theory/astra_copyfail_20261211/ANSWER_mechanism.md | 326 | untr, 12-11 | Astra: copy failure mechanism | Astra | 7; PLAN, delta | - | FREEZE (in place) | commit first |
| docs/theory/astra_copyfail_20261211/INDEPENDENT_DIAGNOSIS.md | 37 | untr, 12-11 | Astra's blind position before reading | Astra | 1; ANSWER_mechanism | - | FREEZE (in place) | commit first |
| docs/theory/astra_copyfail_20261211/INDEPENDENT_alternatives.md | 110 | untr, 12-11 | Astra's blind alternatives | Astra | 5; PLAN, delta | - | FREEZE (in place) | commit first |
| docs/theory/checks/2026-12-02_alpha_block_review.md | 35 | 12-01 | review of the alpha block | reviewer worker | 2; delta, resting_energy | - | FREEZE (in place) | - |
| docs/theory/checks/2026-12-07_copy_loss_REVIEW.md | 33 | 12-07 | review of the copy-loss law | reviewer worker | 3; STORAGE, delta | - | FREEZE (in place) | - |
| docs/theory/checks/2026-12-07_neighbour_sum_REVIEW.md | 35 | 12-07 | review of R1 at Lanczos cost | reviewer worker | 3; delta, s3_lib.py | - | FREEZE (in place) | a .py cites it |
| docs/wiki_ingest_2611.32236.md | 47 | 11-26 | wiki ingest receipt (Kliczkowski) | worker | 0 | - | REMOVE | content is in the wiki |
| docs/workflow_review_2026-11-12.md | 145 | 11-12 | review of rule-file conflicts (11-12) | workflow angle | 2; delta, PLAN_workflow | - | REMOVE | superseded by later CLAUDE.md edits |

## ansatz/ (12 files)
ansatz/code/ is live code: the amp lead's worker is staging the WHOLE-STATE LOOP 8x8 from ansatz/code/wsloop8/ (processes 2362012 and 2362013 running today). Do not move ansatz/.

| path | lines | last | what it is | owner | refs (n; top two) | mandate | action | risk |
|---|---|---|---|---|---|---|---|---|
| ansatz/ANSATZ_MEMO.md | 83 | 10-27 | closed ansatz angle memo | ansatz angle | 5; TRIED, delta | - | FREEZE (in place) | - |
| ansatz/REVIEW_adversarial.md | 152 | 10-24 | adversarial review of the memo | worker | 2; PLAN_ansatz, MEMO | - | FREEZE (in place) | - |
| ansatz/REVIEW_astra_2026-10-26.md | 345 | 10-27 | Astra review after R1 4x6 | Astra | 4; TRIED, delta | - | FREEZE (in place) | TI cites it |
| ansatz/REVIEW_astra_pfaffian_2026-10-28.md | 58 | 10-28 | Astra's first review (five overclaims) | Astra | 3; CLAUDE, PLAN_pfaffian | cited in proj CLAUDE point 8 | FREEZE (in place) | CLAUDE.md pointer |
| ansatz/REVIEW_astra_after_stall_2026-11-01.md | 115 | 11-01 | Astra after the stall | Astra | 1; PLAN_pfaffian | - | FREEZE (in place) | - |
| ansatz/REVIEW_astra_Bdesign_2026-11-03.md | 29 | 11-03 | Astra on design B | Astra | 1; PLAN_pfaffian | - | FREEZE (in place) | - |
| ansatz/lead_blind_ranking_after_stall_2026-11-01.md | 11 | 11-01 | lead's blind ranking before Astra | FN-lead | 1; PLAN_pfaffian | - | FREEZE (in place) | - |
| ansatz/lit/LANDSCAPE.md | 315 | 10-23 | literature map of ansätze | ansatz angle worker | 1; MEMO | - | FREEZE (in place) | - |
| ansatz/lit/NOVELTY.md | 344 | 10-24 | novelty check C1-C4 | ansatz angle worker | 2; PLAN_ansatz, MEMO | - | FREEZE (in place) | - |
| ansatz/code/r1pp_ANALYSIS_BRIEF.md | 28 | 11-29 | R1'' fit brief (copy outside the run dir) | pfaffian angle | 2; MESSAGE_BOARD, launch_r1pp_pdb.sh | root §8 says briefs live in run dirs | FREEZE (in place) | a launcher reads it |
| ansatz/code/r1pp_probe_ANALYSIS_BRIEF.md | 15 | 11-29 | R1'' probe brief | pfaffian angle | 1; launch_r1pp_pdb.sh | as above | FREEZE (in place) | as above |
| ansatz/code/paired_fn/README.md | 67 | 11-12 | README of the shared paired-FN tool | pfaffian angle / shared | 0 (generic name) | - | KEEP | code documentation, not a record |

## handoffs/ (26 files): all KEEP (lead's list)
Every file is a topic note, written for a reader who was not in the session. Mandated by project CLAUDE.md ("handoff notes go to handoffs/ only") and ext; the tutor skill reads them.

| path | lines | last | refs | note |
|---|---|---|---|---|
| 2026-10-31-pfaffian-loop.md | 44 | 11-01 | 1 | pfaffian angle |
| 2026-11-03-learned-correction-map.md | 33 | 12-02 | 1 | FN-lead |
| 2026-11-03-tooling-nqs-libraries.md | 28 | 11-03 | 1 | tooling angle |
| 2026-11-09-architecture-angle.md | 33 | 11-09 | 1 | architecture angle |
| 2026-11-15-r1prime-grade.md | 14 | 11-15 | 1 | pfaffian angle |
| 2026-11-15-sign-g5-vardec.md | 20 | 11-15 | 0 | sign lead |
| 2026-11-16-pfaffian-r1prime-f-diagnosis.md | 34 | 11-16 | 0 | pfaffian angle |
| 2026-11-17-cancellation-diagnosis.md | 29 | 11-17 | 0 | FN-lead |
| 2026-11-17-next-method-proposal.md | 27 | 11-17 | 0 | FN-lead |
| 2026-11-17-sign-copy-limit.md | 35 | 11-17 | 0 | sign lead |
| 2026-11-17-sign-label-reversal.md | 37 | 11-17 | 1 | sign lead |
| 2026-11-18-ratnet.md | 26 | 11-19 | 0 | amp lead |
| 2026-11-20-two-hop-copy-inputs.md | 29 | 11-20 | 1 | amp lead |
| 2026-11-21-bounded-network-copy.md | 24 | 11-21 | 0 | amp lead |
| 2026-11-24-sign-copy-75-bar.md | 27 | 11-24 | 0 | sign lead |
| 2026-11-25-sign-copy-ceiling.md | 21 | 11-26 | 0 | sign lead |
| 2026-11-29-sign-rule-and-storage-limit.md | 33 | 11-29 | 1 | FN-lead |
| 2026-11-29-stored-loop-copy-nesting.md | 36 | 11-29 | 0 | amp lead |
| 2026-11-30-loop-design-and-copy-cost.md | 31 | 11-30 | 2 | FN-lead |
| 2026-12-01-what-we-can-report.md | 29 | 12-01 | 1 | results angle |
| 2026-12-08-pair-product-tables-and-copy-test.md | 40 | untr | 0 | FN-lead; commit first |
| 2026-12-08-roles-sign-floor.md | 40 | untr | 3 | FN-lead; commit first |
| 2026-12-08-step-back-one-step-claim.md | 40 | untr | 0 | FN-lead; commit first |
| 2026-12-09-cheap-forms-of-a-round.md | 34 | untr | 2 | FN-lead; commit first |
| 2026-12-10-stored-loop-8x8-round2.md | 35 | 12-10 | 2 | amp lead |
| 2026-12-11-symmetrised-K-and-amplitude-limit.md | 44 | untr | 0 | FN-lead; commit first |

Optional, not proposed: the skill would merge the topic series (sign copy 11-17 to 11-25, five notes; copy at flat cost 11-18 to 11-21, three notes) into their latest notes. The lead keeps handoffs as they are.

## results/ and other folders (summary only; not proposed for action here)
- results/ (99 .md): 29 dated verdict notes at its top level, all from 09-27 to 10-21. There are 29 subfolders that hold .md files, all last changed between 10-21 and 10-27, except literature/ (3 files, 12-02). Breakdown: consult/ 11, amp_design/ 8, scalable_sign_2026-10-18/ 6, deliverable_C/ 4, lanczos_vs_krylov_scaling/ 3, net_start_4x4/ 3, sign_learnability/ 3, literature/ 3, ten folders with 2, and twelve with 1. TI rows and the README point into these. results/literature/J1J2_BENCHMARKS_COST.md is cited by CLAUDE.md, so keep it.
- Other folders, for completeness (.md count, newest): experiments 38 (11-15), angles 18 (11-03), krylov_sign_structure 17 (10-21), proposals 11 (11-11), session_export 10 (10-21), reviews 4 (11-04), cluster 3 (11-12; A40_SLICES_HOWTO is cited by the Chatty CLAUDE.md), paper 3, runs 2.

## (1) PLAN.md (785 lines now): current vs history

**Current, keep (about 120-150 lines after condensing).**
- l.1-3: the header, rewritten. Point to ROADMAP first, then to docs/plan_history/.
- l.4-23: the PI's eight questions, verbatim (about 10 lines). Their status lines date from 12-08: move them into ROADMAP, or shorten each to one line.
- l.26: the PI's goal, verbatim.
- l.141 and l.147-152: the PI's done-definition (verbatim) and D1-D4. This is the adopted, binding criterion.
- From the 12-14 meeting block (l.428-462), keep these:
  - LEAD'S DECISION l.433-441;
  - REGISTERED 'WHOLE-STATE LOOP 8x8' l.443-445 (the running test: predictions P1-P5, stop lines S1-S3, item 65);
  - PI GO (25) l.458 with the two-arm decision;
  - the PI's tasks verbatim: (9) l.431 roadmap, (15) l.442, (25) l.458, (28) l.461 four-file scheme, (30) l.463 weight dynamics on paper;
  - SIGN ANGLE CLOSED (one line);
  - the ETA line.
- Queue (l.633-724, 92 lines): cut to at most 10 one-line items that still serve D1-D4. Examples: D3 equal cost (designs/2026-12-07_D3...), D4 10x10 (designs/2026-12-04...), the bad-sign start, the symmetrised-K grade.
- Angles (l.732-745): cut to about 3 lines. Sign: CLOSED 12-14. Pfaffian and write-up: silent since 11-17, close or confirm. The rest are closed.
- Cockpit (l.781-785): rewrite. It is stale (12-09: "NOW: 8x8 second round") and does not name the running WHOLE-STATE LOOP 8x8 test.

**History: move verbatim to docs/plan_history/PLAN_full_2026-12-14.md, leaving one pointer line each.**
- l.27-36 G1-G3, the 12-03 result and the equal-cost/cost-scaling paragraphs. Superseded by the 12-14 decision (i) and ROADMAP statement 11. The cost-scaling legs go to ROADMAP open question 1.
- l.38-52 'THE LOOP AS IT STANDS' (11-30). Superseded by ROADMAP's loop paragraph and decision (ii): the sign comes from the Lanczos step, and R1 is dropped. Its 6x6 sign-rule table goes to TRIED (rows exist).
- l.54-59 Stopping rule (11-30, G3). Superseded by D1 and the stop lines of item 65.
- l.61-137: step backs 12-01 to 12-08 (77 lines).
- l.142-146: the four deliverables, superseded by D1-D4.
- l.153-182: STATE 12-08 16:00 and 03:30 and the 12-03 takeover decisions. The roles are now in CLAUDE.md points 10-11.
- l.183-427: the PI TASK 12-08 18:06 thread through the 12-13 results (245 lines). Its results are in TRIED, the theory account items 37-64 and ROADMAP.
- l.428-462: the PI messages (1)-(33) and their answers, except the lines kept above. This is a dated meeting log: it goes to delta_today.md or the archive copy.
- l.463: DONE 12-13 watcher re-arm.
- l.464-520: copy-test STATUS, PI questions, results and prediction from 12-08 and 12-09 (57 lines).
- l.521-530: PI tasks and results from 12-04 to 12-07. Keep one Queue line for the 12-04 approved 10x10 round, if it is still wanted.
- l.532-550: 'Amplitude lead state (2026-12-01)'. This block is the amp lead's and is stale (latest update 12-08). Ask the amp lead first. Line 549 (KEEP the c2_t0b_6x6 tables) moves to CLEANUP_ACTIONS.md or to one PLAN line.
- l.551-632: 'What we understand' (82 lines). MERGE INTO ROADMAP 'What we understand' and keep the evidence pointers. This conflicts with project CLAUDE.md point 7, which names this PLAN section; amend point 7 in the same commit.
- l.725-731: Budget (October). One line survives: "GPU budget open (PI 10-29), ceilings per test".
- l.746-780: Dead ends (35 lines). They are in TRIED (check each). 10 TI rows point to "PLAN.md Dead ends", "PLAN.md 'Test 1'", "'Running'" and "Goal; Section I": repoint them to the plan_history copy.

Target: about 130-150 lines. PLAN.md was edited at 12:16 today by the FN-lead, so do the trim in the FN-lead's session only.

## (2) TRIED_IDEAS.md rows (497 table lines, about 471 idea rows) pointing into each big file
- STORAGE_PROBLEM.md: **190 rows** (as "SP" or the full name).
- PLAN_pfaffian.md: **32**.
- PLAN_sign.md: **24-25**.
- STATUS.md: **17**.
- At least one of these four: **264 rows**.
- Other files with rows pointing at them:
  - Oct files: RESEARCH_MAP 31, PLAN_ansatz 16, CLAUDE_TAKE 13, OPEN_ANGLES 6, FAILED_ROUTES 6, PLAN_architecture 5, HANDOFF_2026-09-29/10-05 3, AMPLITUDE_LEARNING_LEDGER 2, FUTURE_ANGLES 2, PLAN_signgap 1, PLAN_conceptual 1, DESIGN_scalable_loop 1.
  - resting_energy "RE" 35, delta_today "DT" 44, PLAN.md 10.
- None of these can be removed.
- STORAGE_PROBLEM.md should not even move: its pointers use line numbers ("l.3602"), and four rule sources still direct new blocks into it: project CLAUDE.md (header and point 9), ext CLAUDE.md, the paper-check skill (line 46) and the inner_voice hook. Repoint those four rule lines to resting_energy.md/ROADMAP first, then freeze STORAGE_PROBLEM.md at its path.
- If the other frozen top-level files move to archive/, prefix their names in TRIED/handoffs/reports with a mechanical sed, and check that a grep for the bare names comes back empty.

## (3) Files written today (2026-12-14) by running sessions: do not move while the WHOLE-STATE LOOP 8x8 test runs
- **delta_today.md** (12:16). Written by the FN-lead and the amp lead; ansatz/code/wsloop8/ws8_watch.sh and job_finish.sh append VERDICT lines here. It is read by FN-lead's wait_actionable (pid 2264843, pattern 'WHOLE-STATE LOOP 8x8 ... RESULT|S1|S2|S3|STOP|FAIL|QUESTION|BLOCKED'). Rotating it now could hide the wake line.
- **.fnlead_digest.md** (12:17). The digest file of that same wait.
- **PLAN.md** (12:16), **PLAN_sign.md** (12:11, closing line) and **docs/theory/2026-11-26_resting_energy.md** (12:11, item 65e). All written by the FN-lead.
- **docs/theory/REVIEW_item65_2026-12-14.md** (11:39, reviewer) and **docs/roadmap/{ROADMAP,CHECK_roadmap,draft_copy,draft_goal,draft_sign}.md** (11:09-11:17).
- Not .md, but live: **ansatz/code/wsloop8/** (12:04-12:19; ws8pool.py and ws8fit.py running as pids 2362012 and 2362013) and docs/theory/sketches/ (12:11-12:13).
- Uncommitted: tracked and modified are FOUNDATIONS, PLAN, PLAN_sign, TRIED_IDEAS, delta_today and resting_energy. Untracked are 12 .md files: .fnlead_digest*, copy_causes_map, four REVIEW_items*, five handoffs 12-08 to 12-11, plus docs/roadmap/* and astra_copyfail_20261211/*. **Commit these before any freeze or removal.** git cannot restore an untracked file.

## Counts per proposed action (140 files in scope)
| action | top level | docs/ | ansatz/ | handoffs/ | total |
|---|---|---|---|---|---|
| KEEP | 9 | 11 | 1 | 26 | **47** |
| FREEZE | 23 | 30 | 11 | 0 | **64** |
| MERGE INTO ... (then remove or freeze) | 0 | 3 | 0 | 0 | **3** |
| REMOVE | 9 | 17 | 0 | 0 | **26** |

The top level would drop from 39 visible files to 10 if the 21 frozen top-level files other than STORAGE_PROBLEM and PLAN_sign move to archive/. The 10 are CLAUDE, FOUNDATIONS, LEARNER, LESSONS, PLAN, README, TRIED_IDEAS, delta_today, STORAGE_PROBLEM and PLAN_sign; the hidden digest also stays.

## The five cuts with the most clutter for the least risk
1. **Trim PLAN.md from 785 to about 150 lines.** History moves verbatim to docs/plan_history/PLAN_full_2026-12-14.md, and 'What we understand' merges into ROADMAP. Risks: 10 TI pointers to repoint, CLAUDE.md point 7 to amend, and an amp-lead block to clear with the amp lead. Do it in FN-lead's session because the file is live.
2. **Remove the 10 docs/cleanup_manifest_*.md files** (and their .tsv/.sh/.txt companions, 18 more files). Every cleanup they record was executed or found nothing; the only referrers are delta_today and frozen files.
3. **Remove the closed-angle stubs and their satellites.** These are PLAN_cleanup, PLAN_howwework, PLAN_workflow, MESSAGE_BOARD_lead_writeup, docs/workflow_review_2026-11-12 and docs/consolidation_2026-11-12. Only each other or delta refer to them.
4. **Remove the superseded old-style root files:** HANDOFF_2026-10-07/10-12/10-21, AMPLITUDE_HANDOFF_API and .fnlead_digest2. Their only referrer is the old inventory (removed in item 3), plus the README row.
5. **Remove the receipts and briefs:** docs/ingest_2606.02794, docs/wiki_ingest_2611.32236, docs/theory/2026-11-27_literature_gated_sign, docs/reviews/BRIEF_drift_audit and docs/audits/2026-11-30_tried_ideas_gaps. Their content is in the wiki or in TRIED sections L/M; check the contradictions C-A..C-H first.

Larger, but medium risk: move the 21 frozen top-level files (Oct logs, closed angle plans) to archive/. This needs a mechanical repoint of about 120 TI pointers.

## Could not judge
- Whether the **pfaffian angle** (PLAN_pfaffian, silent since 11-17; PLAN Angles still says "RUNNING Test D") and the **write-up angle** (PLAN_writeup, silent since 11-17) are closed. Root §0 keeps an open angle's plan file. Their owners or the PI must say.
- **docs/reviews/2026-11-17_anthropic_feedback_opus_grinding.md**: a text the PI may want to keep or send. It is the PI's call.
- The **amp lead's block in PLAN.md (l.532-550)** and the amp lead's designs: archiving them needs the amp lead's agreement, per the skill's angle-owned rule.
- **Rule conflicts** to fix before any move:
  - CLAUDE.md point 7 names PLAN 'What we understand'.
  - CLAUDE.md point 9, the paper-check skill and the inner_voice hook name STORAGE_PROBLEM 'CURRENT', while the live account is resting_energy.md and ROADMAP.
  - ROADMAP.md is not yet named in any rule file.
  - The skill says "git rm, archive/ holds only README.md", while the lead's scheme freezes cited files in an archive folder.
- **README.md** is on the keep list, but its table is October's: it names STATUS.md as the log and points to the files frozen here. Keeping it "as is" leaves a stale index.
- **TRIED_IDEAS** cites HANDOFF_2026-10-19, which does not exist (broken pointer).
- **Reference counts** are file-name matches. A mention in delta_today counts as a reference, though it is history and cannot be repointed. Counts for short stems (e.g. "STATUS") may include a few unrelated hits.
