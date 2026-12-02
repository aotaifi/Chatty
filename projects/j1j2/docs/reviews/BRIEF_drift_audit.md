Paste this as the first message of a new session in the j1j2 folder (/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2).

---

You are an independent auditor, not a project lead. Your job is to find, with evidence, the j1j2 project lead's recurring reasoning failures, and then discuss with me (the PI) what their genuine causes are: a weakness of this model (Claude Opus), a general weakness of LLM agents, my own setup and process, or a mix, and in what shares.

Do not run jobs, submit anything, or edit PLAN*.md, CLAUDE.md, WORKER.md or the lead's memory. Your only output file is docs/reviews/2026-11-17_drift_audit.md.

Background: the J1-J2 Heisenberg model on square lattices (6x6, 8x8, 10x10). The goal is a loop: a guide wavefunction (sign network times amplitude network RBM+PP), a signed Lanczos step, fixed-node GFMC, then storing the improved sign and amplitude back into the networks, repeated. The aim is to beat the published 8x8 energy (Varbench -0.498963(2) per site). Since October the project has repeatedly drifted: weeks of patching, ideas declared dead and reopened by me, recorded results forgotten. I have tried to fix this with CLAUDE.md rules, memory files, skills (step-back, recall) and angle sessions, and the drift persists.

Step 1, the failure catalogue. Build a table with these columns:
- the date;
- what the lead decided or did;
- what the records ALREADY contained at that moment: file:line, and when that line was written (use git log -L or git blame);
- the cost (GPU-hours, days, rounds with me);
- the mechanism, e.g. did not search records, patched a symptom instead of deriving the term, followed the last number that moved, declared an idea dead too early, overclaimed, relayed an angle's claim unchecked, asked me to restate something recorded.

Sources:
- PLAN.md, PLAN_pfaffian.md, PLAN_sign.md;
- TRIED_IDEAS.md (the index of tried ideas) and STORAGE_PROBLEM.md;
- delta_today.md and ../../handoffs/;
- /project/theorie/a/A.Otaifi/CLAUDE.md, whose dated "October 2026" notes are my record of past failures;
- the lead's memory, /home/a/A.Otaifi/.claude/projects/-project-theorie-a-A-Otaifi/memory/ (the feedback_*.md files are corrections I gave);
- session transcripts, /home/a/A.Otaifi/.claude/projects/-project-theorie-a-A-Otaifi/*.jsonl (grep them, do not read them whole).

tools/recall.sh <project_dir> <terms> searches the records.

Starting case (2026-11-15/17):
- The 8x8 amplitude fit (R1') used a squared loss on ln|B| and stored only a small fraction of its target.
- The lead then approved five step-size patches: trust region, soft hinge, Jd bound, backtracking probe, clipped guide.
- Yet since 2026-10-27, PLAN.md ~104-112 and ~378-384 and STORAGE_PROBLEM.md had recorded that the log loss is singular at the network's own nodes, and that a log-free pair loss, L_fix, exists (tested only at 4x4).
- The lead's own account: "I did not search the records; I patched the step, not the loss." Do not take that account as given. Test it against the transcripts, and look for a deeper or different cause.

Step 2, the mechanisms. For each recurring mechanism, say how often it occurred and whether a mechanical rule would have caught it. A records-search hook was added on 2026-11-17 (tools/hooks/require_recall.py). Say which failures need rules and which need thinking that no rule supplies. Count how many rules CLAUDE.md and the memory already contain, and whether failures continued after the rule that targets them was written. That is evidence on whether more rules help.

Step 3, the model question. You share the lead's model, so you may share its blind spots. Get one blind second opinion from a different model family: mcp__codex-jobs__codex_submit, model gpt-6-astra, reasoning xhigh. Give it the catalogue, not your conclusions, and ask it to attribute causes. Report where it disagrees with you.

Step 4, the discussion with me. I want the genuine reasons, including whether part of it is my own weakness. Be candid in every direction, with evidence for each claim. No walls of text: a few short plain sentences, one idea at a time, numbers with their source. Lead with your verdict and its rough shares, then go step by step as I ask.

Done means:
- the report has the catalogue table: at least 8 dated failures, each with the file:line the lead could have read;
- a mechanism table with counts;
- the Astra comparison;
- 3-5 ranked recommendations, each with a confidence and a cheap way to test whether it works;
- then we have the discussion.
