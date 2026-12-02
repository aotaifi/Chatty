# Consolidation inventory, j1j2 records (2026-11-12)

Inventory step of the consolidate-project skill (section 1), read-only, by a worker. Nothing was moved, edited or deleted. Proposed classes are for the lead's decision (skill section 2); no action is proposed here.

Scope: 56 .md files = 32 at the project root (the brief said 31; `ls *.md` gives 32) + 4 handoffs/ + 5 docs/reports/ + 11 proposals/ + 4 reviews/. Skipped: runs/, experiments/, results/, code dirs.

Method and caveats
- lines = `wc -l`; last commit = `git log -1 --format=%cs -- <file>` per file. `handoffs/2026-11-03-learned-correction-map.md` is untracked (no commit). Uncommitted edits exist in MESSAGE_BOARD_lead_pfaffian.md, PLAN_pfaffian.md, TRIED_IDEAS.md (their commit date is not their last edit).
- referenced by = fixed-string grep of the file's basename over: /project/theorie/a/A.Otaifi/CLAUDE.md, Chatty/organize/CLAUDE.md, Chatty/organize/AGENTS.md, projects/j1j2/CLAUDE.md, ~/.claude/CLAUDE.md (no hit anywhere), the 21 ~/.claude/skills/*/SKILL.md, every .md in scope, plus scripts/ and ansatz/code (counted as "code: n file(s)"). RULE files are in bold. The file itself is excluded. A basename hit is a mention, not necessarily an instruction (generic names such as CLAUDE.md, README.md, PLAN.md, delta_today.md match many prose mentions; other skills' mentions of "CLAUDE.md" mean the root file).
- Content summaries are from head and tail. Classes follow the skill definitions; "superseded" needs its content to live in a mandated file, judged from PLAN.md and the angle statuses.

## Counts

mandated 18, live reference 11, superseded 27, clutter 0 (every file has at least one inbound mention, or a closed-angle owner, so none is both unreferenced and content-free; HANDOFF_2026-10-07/-10-12/-10-21 and handoffs/2026-10-31..11-09 have no inbound mention at all).

## Table

| file | lines | last commit | referenced by | one-line content | proposed class: reason |
|---|---|---|---|---|---|
| AMPLITUDE_HANDOFF_API.md | 42 | 2026-10-03 | other .md: README.md, STATUS.md | Spec (10-03) of the callable flat positive-amplitude interface the K1/FN loop accepts. | **superseded**: describes the refit-loop handoff closed by L8 (docs/reports/2026-10-26); no plan or script links it |
| AMPLITUDE_LEARNING_LEDGER.md | 43 | 2026-10-27 | **RULE organize/CLAUDE.md** | other .md: CLAUDE_TAKE.md, FUTURE_ANGLES.md, HANDOFF_2026-10-05.md, PLAN.md, STATUS.md, TRIED_IDEAS.md | Ledger (10-03) of every attempt to turn FN info into a callable amplitude, with verdicts. | **superseded**: rows are indexed in TRIED_IDEAS.md; PLAN.md cites it once, inside a historical step-back |
| CLAUDE.md | 111 | 2026-11-12 | **RULE root/CLAUDE.md, RULE organize/AGENTS.md, RULE organize/CLAUDE.md; skills: cleanup, cluster-jobs, consolidate-project, learn, migrate, qmc-statistics, resume-run, second-brain, takeover, tutor** | other .md: FOUNDATIONS.md, HANDOFF_2026-10-12.md, HANDOFF_2026-10-21.md, LESSONS.md, MESSAGE_BOARD_lead_pfaffian.md, PLAN.md, PLAN_ansatz.md, PLAN_howwework.md +6 more | PI+lead working agreement (2026-10-28, points 1-8: mechanism before run, one open question, FOUNDATIONS). | **mandated**: the project rule file |
| CLAUDE_TAKE.md | 85 | 2026-10-27 | other .md: FUTURE_ANGLES.md, HANDOFF_2026-10-05.md, HANDOFF_2026-10-07.md, HANDOFF_2026-10-12.md, RESEARCH_MAP.md, TRIED_IDEAS.md | Claude's opinion/findings log 10-03..10-09 plus Workspace message digest. | **superseded**: early-October opinion log; named only by the old HANDOFFs and RESEARCH_MAP |
| delta_today.md | 1723 | 2026-11-12 | **RULE root/CLAUDE.md, RULE organize/CLAUDE.md; skills: catch-up-quick, cleanup, cluster-jobs, consolidate-project, migrate, second-brain, step-back, takeover** | other .md: PLAN.md, PLAN_pfaffian.md, PLAN_sign.md, TRIED_IDEAS.md, 2026-11-11_10x10_prep.md | code: 33 file(s) | Append-only dated action log, 10-21 to 11-12 (1722 lines; earlier months not here). | **mandated**: root CLAUDE.md 8 and skills name it; rotate whole past months to delta/YYYY-MM.md |
| DESIGN_scalable_loop_2026-10-13.md | 516 | 2026-10-20 | other .md: HANDOFF_2026-10-21.md, TRIED_IDEAS.md | Opus design (10-13) of the size-consistent local-sign-step + FN loop; 'nothing here has been run'. | **superseded**: overtaken by L8 closure, the 10-26 refocus and the Pfaffian-angle loop; cited only by STATUS, HANDOFF-10-21, TRIED_IDEAS |
| DISCUSSION_sign_2026-11-08.md | 147 | 2026-11-11 | other .md: PLAN_sign.md, delta_today.md | PI sign discussion points P1-P8 (OPEN/RUNNING/PARKED), ends with decision: keep the global step. | **live reference**: PLAN_sign.md (open angle) points to it as the open discussion |
| docs/reports/2026-10-26_l8_loop_round_8x8.md | 27 | 2026-10-26 | other .md: FAILED_ROUTES.md, FUTURE_ANGLES.md, OPEN_ANGLES.md, PLAN.md, README.md, RESEARCH_MAP.md, STATUS.md, TRIED_IDEAS.md +1 more | Test L8: one loop round at 8x8 cannot keep the correction gain; refit closed. | **mandated**: docs/reports/ is the settled-result home (root CLAUDE.md 8) |
| docs/reports/2026-10-27_local_product_krylov.md | 23 | 2026-10-27 | other .md: PLAN.md, TRIED_IDEAS.md, delta_today.md | Local products of Krylov factors keep none of the global step's FN gain at 6x6 (3.5247e-5 vs 5.5738e-6). | **mandated**: docs/reports/ (settled result) |
| docs/reports/2026-10-31_label_free_loop_6x6.md | 75 | 2026-11-01 | other .md: PLAN.md, 2026-10-31-pfaffian-loop.md | Label-free loop at 6x6: augmented guide 4.37e-6, saturates after ~3 rounds. | **mandated**: docs/reports/ (settled result) |
| docs/reports/2026-11-03_addon_10x10_vit_fn.md | 17 | 2026-11-03 | other .md: PLAN.md, delta_today.md | FN p=0 on the published 10x10 ViT: -0.497682(4), gain 5(6)e-6, add-on test A stops. | **mandated**: docs/reports/ (settled result) |
| docs/reports/2026-11-04_sampled_storage_v.md | 21 | 2026-11-04 | other .md: delta_today.md | Test V: storage step fitted from 4e5 samples keeps r_V 0.4636 vs 0.4929 exact (ratio 0.941) at 6x6. | **mandated**: docs/reports/ (settled result) |
| FAILED_ROUTES.md | 14 | 2026-10-27 | **RULE organize/AGENTS.md, RULE organize/CLAUDE.md** | other .md: AMPLITUDE_LEARNING_LEDGER.md, PLAN.md, README.md, TRIED_IDEAS.md | 14-line list of blocked routes (stoquasticization etc.); trailing stale 'current focus' with a 10-27 correction. | **superseded**: TRIED_IDEAS.md and PLAN Dead ends hold the routes; only ORG/AGENTS (ChatGPT loop) and ORG/CLAUDE still name it |
| FOUNDATIONS.md | 9 | 2026-10-28 | **RULE j1j2/CLAUDE.md; skills: consolidate-project** | other .md: PLAN_howwework.md, delta_today.md | Table of non-obvious claims the project rests on (F1..), claim|equation|assumption|source|where used. | **mandated**: named by project CLAUDE.md point 7 |
| FUTURE_ANGLES.md | 11 | 2026-10-27 | other .md: TRIED_IDEAS.md | User ideas 10-06 (bad start, ...) each marked ANSWERED/CLOSED 10-27. | **superseded**: every item already carries a closure line; only TRIED_IDEAS cites it |
| HANDOFF_2026-09-29.md | 24 | 2026-10-03 | other .md: STATUS.md, TRIED_IDEAS.md | Fresh-chat handoff 09-29 (Mac paths, H100 vs A40, 'read STATUS.md first'). | **superseded**: old-style root handoff, plan has overtaken it |
| HANDOFF_2026-10-05.md | 62 | 2026-10-27 | other .md: HANDOFF_2026-10-07.md, TRIED_IDEAS.md | Handoff 10-05: 'Read this first', then CLAUDE_TAKE and LEDGER; setup, paper plan. | **superseded**: old-style root handoff; claims 'read first' (see conflicts) |
| HANDOFF_2026-10-07.md | 27 | 2026-10-07 | none | Handoff 10-07 after weekly-limit death: read RESEARCH_MAP, this, CLAUDE_TAKE; benchmark energies. | **superseded**: old-style root handoff, plan has overtaken it; unreferenced |
| HANDOFF_2026-10-12.md | 25 | 2026-10-25 | none | Handoff 10-12: where we stand (plain words), read ORG/CLAUDE, RESEARCH_MAP 3h-3p, CLAUDE_TAKE. | **superseded**: old-style root handoff, plan has overtaken it; unreferenced |
| HANDOFF_2026-10-21.md | 27 | 2026-10-21 | none | Handoff 10-21: goal loop, read with RESEARCH_MAP.md and CLAUDE.md; Workspace down note. | **superseded**: old-style root handoff (pre-L8 refocus); unreferenced |
| handoffs/2026-10-31-pfaffian-loop.md | 44 | 2026-11-01 | none | Pfaffian angle handoff: label-free 6x6 loop built, Round 4 pre-registered. | **mandated**: handoffs/ is mandated; topic overlaps docs/reports 10-31 and PLAN_pfaffian; merge into latest per skill |
| handoffs/2026-11-03-learned-correction-map.md | 33 | untracked | none | Pretrained learned correction map and relaxed FN constraint: both closed, no runs. UNTRACKED in git. | **mandated**: handoffs/ is mandated; not committed yet |
| handoffs/2026-11-03-tooling-nqs-libraries.md | 28 | 2026-11-03 | none | Tooling angle: reuse no NQS library; levers are two-swap kernel and image count. | **mandated**: handoffs/ is mandated; angle CLOSED 11-03 (may merge with PLAN_tooling result line) |
| handoffs/2026-11-09-architecture-angle.md | 33 | 2026-11-09 | none | Architecture angle closed: no candidate passes C1+C2; more PPs the only cheap route. | **mandated**: handoffs/ is mandated; angle CLOSED 11-09 |
| LESSONS.md | 57 | 2026-11-12 | **skills: consolidate-project** | other .md: PLAN.md, PLAN_pfaffian.md, PLAN_sign.md, delta_today.md | Shared topic-sorted lessons (lesson | cost | record), PI request 11-05 overriding the no-lessons-file rule. | **mandated**: project record named by the consolidate-project skill; edited 11-12 |
| MESSAGE_BOARD_lead_pfaffian.md | 73 | 2026-11-12 | other .md: PLAN.md, PLAN_pfaffian.md, delta_today.md | Emergency append-only board lead<->Pfaffian angle (set up 11-11; newest 11-12 12:35). | **live reference**: in use by two live sessions, cited by PLAN and PLAN_pfaffian; modified, uncommitted |
| OPEN_ANGLES.md | 40 | 2026-10-27 | other .md: HANDOFF_2026-09-29.md, README.md, STATUS.md, TRIED_IDEAS.md | Parked side projects (09-30); tail has a stale 'active campaign' line corrected 10-27. | **superseded**: its items are resolved/closed; cited by README, STATUS, HANDOFF-09-29 only |
| PLAN_ansatz.md | 554 | 2026-10-27 | other .md: OPEN_ANGLES.md, PLAN.md, TRIED_IDEAS.md, delta_today.md | code: 27 file(s) | Ansatz-pioneer angle plan 10-23..10-27; closed, storage findings handed to Pfaffian angle. | **superseded**: angle CLOSED 2026-10-27 per PLAN.md Angles (554 lines; 27 code hits are path comments) |
| PLAN_architecture.md | 99 | 2026-11-09 | other .md: PLAN.md, TRIED_IDEAS.md, delta_today.md, 2026-11-09-architecture-angle.md, 2026-11-05_architecture_angle_brief.md | Architecture angle: amplitude network for the Jacobi loop; closed 11-09, no candidate passes C1+C2. | **superseded**: angle CLOSED 2026-11-09 per PLAN.md Angles; result is TRIED_IDEAS AR1-AR5 |
| PLAN_conceptual.md | 32 | 2026-10-22 | other .md: TRIED_IDEAS.md | Conceptual angle (10-22): physics of the loop's five blocks with the PI; MEMO deliverable; last entry 10-22. | **superseded**: PLAN.md Angles says 'conceptual: archived' (not marked CLOSED); no content after 10-22 |
| PLAN_howwework.md | 24 | 2026-10-28 | other .md: PLAN.md | How-we-work angle (10-28): closed; outcome is projects/j1j2/CLAUDE.md; two-week look criterion. | **superseded**: its outcome lives in CLAUDE.md; PLAN.md Angles still lists it as waiting for PI (stale line) |
| PLAN.md | 674 | 2026-11-12 | **RULE root/CLAUDE.md, RULE organize/CLAUDE.md, RULE j1j2/CLAUDE.md; skills: catch-up-quick, cleanup, consolidate-project, migrate, paper-q, second-brain, step-back, takeover** | other .md: FAILED_ROUTES.md, FUTURE_ANGLES.md, LESSONS.md, OPEN_ANGLES.md, PLAN_ansatz.md, PLAN_architecture.md, PLAN_conceptual.md, PLAN_howwework.md +13 more | code: 10 file(s) | Project plan: goal, motivation, closed OQs, roadmap, understanding, queue, running, angles, dead ends, cockpit. | **mandated**: root CLAUDE.md 8, project CLAUDE.md; 674 lines, ~61% historical (see (b)) |
| PLAN_pfaffian.md | 2405 | 2026-11-09 | other .md: MESSAGE_BOARD_lead_pfaffian.md, PLAN.md, PLAN_ansatz.md, PLAN_sign.md, TRIED_IDEAS.md, delta_today.md, 2026-10-31-pfaffian-loop.md, 2026-11-01_next_step_options.md +4 more | code: 151 file(s) | Pfaffian/network-expert angle: step-backs, tests A..R, R1-R3 on retrained 8x8; running Test D/R1'. | **mandated**: OPEN angle (running jobs; PLAN.md Angles); 2405 lines, modified uncommitted |
| PLAN_signgap.md | 79 | 2026-10-29 | other .md: PLAN.md, TRIED_IDEAS.md, delta_today.md | Sign gap as size-converging correction; KILL at stage A, gap does not converge with size. | **superseded**: angle CLOSED 2026-10-29 per PLAN.md Angles; result is in PLAN Dead ends |
| PLAN_sign.md | 1368 | 2026-11-12 | other .md: PLAN.md, TRIED_IDEAS.md, delta_today.md | code: 1 file(s) | Sign-storage angle (10-30..11-12): stored-sign tests T-*, S_-7; next T-K7 pre-registered. | **mandated**: OPEN angle with active tests; NOT listed in PLAN.md '## Angles' (gap) |
| PLAN_tooling.md | 117 | 2026-11-04 | other .md: PLAN.md, delta_today.md, 2026-11-03-tooling-nqs-libraries.md, 2026-11-04_v_go_review_opus.md | Tooling angle: no NQS library reuse; ranked table, benchmark B1, 10x10 CNN-MPS facts. | **superseded**: angle CLOSED 2026-11-03 per PLAN.md Angles |
| proposals/2026-10-23_next_major_calc.md | 39 | 2026-10-23 | none | Lead draft v1 of the next major calculation, before two review rounds. | **superseded**: replaced by v2_final the same day |
| proposals/2026-10-23_next_major_calc_v2_final.md | 32 | 2026-10-23 | other .md: delta_today.md | Final plan after two review rounds (Opus reviewer accept ~75%); references ansatz/conceptual angles. | **superseded**: the calculation was overtaken by the 10-26 refocus and L8; only delta cites it |
| proposals/2026-11-01_next_step_options.md | 45 | 2026-11-02 | other .md: delta_today.md | Options for the PI after the 6x6 loop (A: 10x10 add-on...); nothing run. | **superseded**: PI chose; PLAN.md closed-OQ block and Queue carry the outcome |
| proposals/2026-11-05_architecture_angle_brief.md | 41 | 2026-11-08 | other .md: PLAN_architecture.md, delta_today.md | Angle brief for architecture angle, incl. 11-08 gated hybrid. | **superseded**: angle CLOSED 11-09; brief served its purpose |
| proposals/2026-11-05_cnn_mps_twoswap_cost.md | 46 | 2026-11-05 | other .md: PLAN.md, PLAN_architecture.md, delta_today.md, 2026-11-05_architecture_angle_brief.md | CNN-MPS two-swap ratio cost at 8x8/14x14 (reading and arithmetic). | **live reference**: cited by PLAN.md and PLAN_architecture; the cost numbers back the Queue/architecture result |
| proposals/2026-11-08_tail_fitting_literature.md | 75 | 2026-11-08 | other .md: PLAN_pfaffian.md, delta_today.md, 2026-11-05_architecture_angle_brief.md | Tail-fitting literature survey; no published method targets ratio fits at 1e-9..1e-15. | **live reference**: cited by PLAN_pfaffian (open angle) for the R1 separator |
| proposals/2026-11-09_base_retrain_8x8.md | 55 | 2026-11-09 | other .md: PLAN.md, delta_today.md, 2026-11-11_10x10_prep.md | Retrain 8x8 base RBM+PP to published quality; plan, cost probe, stop rule. | **live reference**: cited by PLAN.md and by the 10x10 prep; executed (result in PLAN Running) but holds the stop rule and costs |
| proposals/2026-11-10_released_8x8_weights.md | 16 | 2026-11-09 | other .md: delta_today.md | Survey: no released loadable 8x8 RBM+PP weights; only route is emailing Nomura. | **live reference**: unique content (survey result) not in PLAN; cited by delta only |
| proposals/2026-11-10_request_nomura_draft.md | 24 | 2026-11-09 | other .md: delta_today.md | Draft email to Y. Nomura requesting 8x8 RBM+PP parameters; NOT sent (PI to send). | **live reference**: pending PI action; unique content |
| proposals/2026-11-11_10x10_prep.md | 46 | 2026-11-11 | other .md: PLAN.md, delta_today.md | 10x10 prep: stock-take of 10x10 RBM+PP networks, costs; nothing submitted. | **live reference**: cited by PLAN.md (Queue 10x10 stage) |
| proposals/2026-11-11_R123_retrained_brief.md | 17 | 2026-11-11 | other .md: PLAN_pfaffian.md, delta_today.md | Brief for Pfaffian angle: 3-round loop on retrained 8x8 base (GO 11-11, ceiling 40 H100-h). | **live reference**: the live brief for running work; cited by PLAN_pfaffian |
| README.md | 54 | 2026-10-27 | **RULE organize/AGENTS.md, RULE organize/CLAUDE.md; skills: cluster-jobs, consolidate-project** | other .md: CLAUDE_TAKE.md, HANDOFF_2026-10-05.md, HANDOFF_2026-10-21.md, PLAN.md, PLAN_pfaffian.md, PLAN_tooling.md, RESEARCH_MAP.md, TRIED_IDEAS.md +3 more | code: 9 file(s) | Project index: psi=s*a split, K1 step + FN, loop closed on 4x4, tested 6x6/8x8. | **live reference**: project index; the RULE hits are generic "README.md" mentions, not instructions; content dated 10-27 and partly stale |
| RESEARCH_MAP.md | 222 | 2026-10-27 | **RULE organize/CLAUDE.md** | other .md: HANDOFF_2026-10-07.md, HANDOFF_2026-10-12.md, HANDOFF_2026-10-21.md, PLAN.md, TRIED_IDEAS.md | Living research map, last header update 10-07, last commit 10-27; sections 1-3p story, queued ws1 jobs. | **superseded**: state moved to PLAN.md; still named 'read first' by ORG/CLAUDE (conflict a1) |
| reviews/2026-10-28_loop_fixed_point_review.md | 87 | 2026-10-28 | other .md: PLAN.md, delta_today.md | Worker review of loop-C fixed point E*=T/(1-r); exact-solve numbers in 1e-6 units. | **superseded**: cited only inside PLAN's historical ROADMAP (l.164); claim since closed |
| reviews/2026-10-28_true_EFN_gradient_review.md | 191 | 2026-10-28 | other .md: PLAN.md | code: 1 file(s) | Derivation review of the 'true E_FN gradient' scheme (no jobs). | **superseded**: cited only inside PLAN's historical ROADMAP (l.219); scheme is a closed dead end |
| reviews/2026-11-04_v_go_review_opus.md | 79 | 2026-11-04 | other .md: PLAN_pfaffian.md, delta_today.md, 2026-11-04_sampled_storage_v.md | Adversarial go/no-go on Test V; verdicts Q3 cancel 17695322, Q4 stored-sign tax at 8x8. | **live reference**: cited by PLAN_pfaffian (open) and the V report |
| reviews/REVIEW_astra_signgap_2026-10-29.md | 83 | 2026-10-29 | other .md: PLAN_signgap.md, TRIED_IDEAS.md, delta_today.md | Astra review: 1e-4 sign-gap claim unsupported; finite-size terms must cancel. | **superseded**: sign-gap angle CLOSED (KILL, PLAN Dead ends); cited by PLAN_signgap/TRIED_IDEAS |
| STATUS.md | 959 | 2026-10-27 | **RULE organize/AGENTS.md, RULE organize/CLAUDE.md** | other .md: AMPLITUDE_LEARNING_LEDGER.md, DESIGN_scalable_loop_2026-10-13.md, HANDOFF_2026-09-29.md, OPEN_ANGLES.md, PLAN.md, README.md, TRIED_IDEAS.md, delta_today.md +1 more | Chronological research status, 2026-10-03 .. 10-27 entries (959 lines), 'Read STATUS.md first' at l.355. | **superseded**: state moved to PLAN.md; still named 'read first' by ORG/AGENTS (conflict a2) |
| STORAGE_PROBLEM.md | 97 | 2026-10-27 | **RULE j1j2/CLAUDE.md** | other .md: PLAN.md, PLAN_ansatz.md, PLAN_pfaffian.md, delta_today.md | code: 2 file(s) | Three storage issues near the nodes (weighting, ...), PI+ansatz lead 10-27; 6x6 launcher prepared, not submitted. | **mandated**: named in project CLAUDE.md header; PLAN's 'Open: storage' section (l.378) points here; content partly overtaken by 11-01 closure |
| TRIED_IDEAS.md | 351 | 2026-11-09 | **RULE organize/CLAUDE.md, RULE j1j2/CLAUDE.md; skills: consolidate-project** | other .md: FAILED_ROUTES.md, PLAN.md, PLAN_howwework.md, PLAN_pfaffian.md, RESEARCH_MAP.md, STORAGE_PROBLEM.md, 2026-10-31-pfaffian-loop.md | Index of ~180 tried ideas with mechanism and deciding number (rows to P30). | **mandated**: named by project CLAUDE.md points 3,7 and ORG/CLAUDE |

## (a) Files that each claim to be the current state or "read first"

Rule-file conflict (the worst kind, because a fresh session reads the rule files before anything else):

1. `Chatty/organize/CLAUDE.md` line 3: "Read projects/j1j2/RESEARCH_MAP.md first for the state of the J1-J2 project; AGENTS.md holds the other agent's (ChatGPT loop) rules."
   Same file line 17: "Be the project lead: own opinions, disagree when warranted, organise the discussion, keep RESEARCH_MAP.md current."
   Same file lines 37-38: "PLAN.md's dead-end list is not complete; the records are split across PLAN.md, RESEARCH_MAP.md, STATUS.md, AMPLITUDE_LEARNING_LEDGER.md, FAILED_ROUTES.md, delta_today.md, ..." (a records-are-split lesson, partly addressed by TRIED_IDEAS.md).
2. `Chatty/organize/AGENTS.md` line 30: "1. Read `projects/j1j2/STATUS.md` first." and line 35: "6. After a decisive result, update STATUS.md before ending the session." Also line 31: "2. Read `projects/j1j2/FAILED_ROUTES.md` before reviving an old idea."
3. Against them: root `/project/theorie/a/A.Otaifi/CLAUDE.md` section 8 (line 376) makes `PLAN.md` the research plan "as it stands"; `PLAN.md` line 1: "PLAN (J1-J2 FN/Krylov loop) - current state only; history in delta_today.md, experiments/compress_6x6/README.md, RESEARCH_MAP.md"; `projects/j1j2/CLAUDE.md` line 9 lists "PLAN.md, TRIED_IDEAS.md, STORAGE_PROBLEM.md" and point 7 names PLAN.md "What we understand", FOUNDATIONS.md, TRIED_IDEAS.md as where understanding lives. RESEARCH_MAP.md and STATUS.md were last committed 2026-10-27 (header of RESEARCH_MAP "updated 2026-10-07"); PLAN.md and CLAUDE.md 2026-11-12. So three rule files give three different "read first" targets (RESEARCH_MAP, STATUS, PLAN).

Non-rule files claiming the same role:
- `RESEARCH_MAP.md` line 1: "research map (living document, updated 2026-10-07)"; line 3 "One page that holds the thread of our discussions".
- `STATUS.md` line 355: "- Read STATUS.md first, then OPEN_ANGLES.md only if needed." (the file is a dated log, 2026-10-03 to 10-27).
- `HANDOFF_2026-09-29.md` line 3: "Read this project's STATUS.md first. OPEN_ANGLES.md contains parked side threads ..."
- `HANDOFF_2026-10-05.md` line 3: "Read this first in a new session, then `CLAUDE_TAKE.md` (findings log) and `AMPLITUDE_LEARNING_LEDGER.md`."
- `HANDOFF_2026-10-07.md` line 4: "Read in this order: RESEARCH_MAP.md (one-page map), this file, CLAUDE_TAKE.md (log, latest sections at the end), HANDOFF_2026-10-05.md (setup/rules)."
- `HANDOFF_2026-10-12.md` line 3: "Read in this order: ~/Chatty-organize/CLAUDE.md (rules, working style), projects/j1j2/RESEARCH_MAP.md (one-page map; sections 3h-3p are the current story), this file, CLAUDE_TAKE.md (log, last sections)."
- `HANDOFF_2026-10-21.md` line 1: "Handoff 2026-10-21 (J1-J2 FN/Krylov loop) - read with RESEARCH_MAP.md and CLAUDE.md".
- Consistent with PLAN as state (no conflict): `proposals/2026-11-05_architecture_angle_brief.md` line 4: "Read first: projects/j1j2/CLAUDE.md (agreement 1-8), PLAN.md".
- Also `OPEN_ANGLES.md` last line ("The active campaign is the FN -> amplitude handoff -> Krylov loop ...") and `FAILED_ROUTES.md` last line ("Current focus is the fixed-node amplitude solve <-> sign reconstruction loop") each carry a 10-27 "CORRECTION: stale" note, i.e. they were already found to be wrong about the current state.

Not seen: ~/.claude/CLAUDE.md contains none of these names; no skill SKILL.md names RESEARCH_MAP or STATUS as read-first (grep on the 21 skills; mentions only of CLAUDE.md, PLAN.md, delta_today.md, LESSONS.md, TRIED_IDEAS etc.).

## (b) PLAN.md (674 lines): current vs closed/historical

| lines | section | status |
|---|---|---|
| 1-7 | title, Goal (PI 11-04), L8 closure note, 10x10 correction | current |
| 8-17 | Motivation: the project's questions (PI 11-12) | current |
| 18-39 | Where we stand (2026-10-25; energies/site) | historical (dated 10-25, before the 10-26 refocus and later results) |
| 40-52 | Open question: can the loop be rescued? (PI 10-26) | historical (answered by the 11-01 closure) |
| 53-61 | OPEN QUESTION (PI 11-02) ANSWERED 11-03: NO at p=0 | closed (keep one line + report pointer) |
| 62-68 | OPEN QUESTION CLOSED 2026-11-01 | closed |
| 69-93 | (closed) OPEN QUESTION set 10-29 | closed |
| 94-377 | ROADMAP (PI 10-27): back to basics; stages 1-3 (stage 1 line 98 ff, stage 2 l.374, stage 3 l.376); 284 lines | old roadmap, historical |
| 378-393 | Open: storage near the nodes (PI + ansatz lead, 10-27) | historical (details live in STORAGE_PROBLEM.md; overtaken by the 11-01 closure) |
| 394-403 | Step back 10-27 (second) | marked SUPERSEDED in its own heading |
| 404-410 | Step back 10-27, proposal RETRACTED | historical |
| 411-419 | Step back 11-01 (stored sign) | historical (outcomes already in What we understand) |
| 420-430 | Step back 11-03 (f_J defect) | historical (refinement confirmed; folded into understanding) |
| 431-511 | What we understand | current |
| 512-601 | Queue (10x10 stage etc.) | current |
| 602-623 | Running (2026-11-12 migrate) | current |
| 624-630 | Budget | current |
| 631-643 | Angles | current but contains stale lines (howwework "waits for the PI", conceptual "archived", sign angle missing) |
| 644-671 | Dead ends (number, run) | current |
| 672-674 | Cockpit (STATUS/NEXT) | current |

Totals: historical/closed lines 18-430 = 413 lines (61%); current 1-17 and 431-674 = 261 lines (39%). The line ranges follow the `##` headings; a few closed-question blocks (53-93) may carry a still-useful one-line answer worth keeping as the pointer the skill describes.

## (c) PLAN_<angle>.md versus the Angles section of PLAN.md (lines 631-643)

Marked CLOSED in PLAN.md `## Angles`:
- architecture, closed 2026-11-09: PLAN_architecture.md (99 lines).
- tooling, closed 2026-11-03: PLAN_tooling.md (117 lines).
- ansatz, closed 2026-10-27 ("no jobs; session can be archived"): PLAN_ansatz.md (554 lines).
- sign-gap, closed 2026-10-29 (KILL at stage A): PLAN_signgap.md (79 lines).

Not marked CLOSED, but the file is done or dead (lead to decide):
- conceptual: PLAN.md says "conceptual: archived" (no CLOSED date); PLAN_conceptual.md (32 lines) last entry 10-22.
- how-we-work: PLAN.md says "no runs; waits for the PI", but PLAN_howwework.md line 1 says "closed"; outcome is projects/j1j2/CLAUDE.md.

Open (keep): PLAN_pfaffian.md (running Test D / R1'; 2405 lines) and PLAN_sign.md (1368 lines, next T-K7). PLAN_sign.md has no entry in the `## Angles` list at all (the sign angle appears only in prose at PLAN.md lines 66, 417, 422, 425, 469): a gap to fix when PLAN.md is trimmed.
