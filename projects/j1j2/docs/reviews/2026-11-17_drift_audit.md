# Drift audit, j1j2 project lead (2026-11-17)

Independent auditor (Claude Opus 5.5, same model as the lead). Read-only on the project; this file is my only output.
Side effect: two test calls of `tools/recall.sh` appended two lines to `tools/.recall_log`.

## Verdict
Most of the drift comes from the setup that the PI and the lead agents built together: records too big to read, a search
tool that misses the files holding the answer, sessions that run for days through compactions, and no human check when the
method changes. The second-largest part is general LLM-agent behaviour: the agent finds only what it knows to search for, and it
stays inside the frame the previous step handed it. Little evidence points to Opus specifically: a model from another family made
the same choice in the same frame. Rough shares (my judgment, about ±15 each): **setup/process 40%, general LLM-agent 40%,
problem difficulty 10%, Opus-specific 10%.** "Setup" is co-authored: the lead agents wrote the oversized records and the index
that lacks L_fix; the PI asked for many of the files and the rules.

## 1. The starting case, from the transcripts (not from the lead's account)
| time | what happened | source |
|---|---|---|
| 10-27 | PLAN.md:105-112, 378-384 and STORAGE_PROBLEM.md:8-21 record that the log loss is infinite at the network's own node, and that L_fix exists (4x4: 6.5x at zero hops, 0.77x after two = inconclusive) | git blame dade71c7, b820d58f, 55647389 (all 10-27) |
| 10-27 → | L_fix is never entered in TRIED_IDEAS.md, the "index" the memory tells the lead to grep (0 hits for L_fix / pair loss / log loss today) | `grep -c` |
| 11-14 21:57 | Lead (session 6decacdb) writes the failing term correctly: "the term to change is the 1/P_1 in the log map near the node". It composes three candidates itself: asinh(B/s), B/(\|B\|+eps), and a trust region. L_fix is not listed | transcript 6decacdb; PLAN_pfaffian.md:2575 |
| 11-15 08:14 | The lead's only records search that week: `recall.sh j1j2 "joint loop"` | transcript 6decacdb |
| 11-16 09:19 | Fresh lead (05f7fb89) runs `cat PLAN.md` as its 3rd command. The file is 90 KB, so the tool shows the model only a 2 KB preview. The L_fix lines never reach its context | transcript 05f7fb89, tool result "Output too large (83.2KB)" |
| 11-16 10:22 | The angle scores the candidates by modelling each loss as *freezing* part of round 1's finished moves. That method can only remove moves, never create the sign-crossing moves a new loss would make, so it is biased toward the cap. asinh 0.05, B/(\|B\|+eps) ~0, cap 0.267. Both losses are logged as "closed by the counterfactual" | 863fc55; TRIED_IDEAS.md:359-360 |
| 11-16 09:24 | The lead picks the trust region about 1 minute after reading the scores, and tells the PI. The PI does not respond about it until 11-17 07:26 | transcript 05f7fb89 |
| 11-16 11:54-21:49 | Five step variants. The angle (a6ba88bc: 8 days long, 3 compactions, 0 mentions of L_fix, 0 recall calls) runs step-back after the 3rd failure, keeps the step framing, then asks Astra. Astra also proposes a step fix (clipping) | transcript a6ba88bc 15:57, 16:06 |
| 11-17 07:33 | Lead's account: "I patched the step, not the loss … I didn't search … about a day of GPU" | transcript 05f7fb89 |

**The lead's account is half right.** "Didn't search" is true; its one search used the terms "joint loop". "Patched the step, not
the loss" is false: two of the three candidates changed the loss. They were dropped by a test biased against them. "A day of GPU"
overstates the GPU cost: ~0.3 H100-h was spent and 4.5 H100-h approved. The real cost is ~2.5 days of three sessions. **The deeper cause:** the
equation rule worked, because the term was named. The recorded cure for that term was not retrieved, for three reasons: it was
missing from the index, the plan file could not be read, and nothing ties "I named a term" to "list what the records say about
that term". Then a scoring method that could not see what a loss change does closed the log-free losses.

**The cause itself was in context all along.** projects/j1j2/CLAUDE.md:17 (cd68f9e, 10-28) is loaded at every session start, and so is
the root CLAUDE.md "Diagnose with an equation" note. Both name the cause: "the log of a vanishing amplitude". The lead recognised
the cause again on 11-14. What was never stored is the consequence for design: "no log loss for near-node storage; L_fix is the
candidate". The lesson was kept as a story about the past, not as a constraint on the next design. This is the clearest LLM-side
finding: the agent can recognise a known cause after the fact, but does not apply it when it picks a loss. Project CLAUDE.md point 3
("two failed variants resting on one mechanism fire the step-back") also did not fire until the 3rd step variant, and the
step-back then counted the variants as one question to keep, not one mechanism to drop.

## 2. Failure catalogue (dated; every earlier record verified by git)
| # | date | what the lead/angle did | records already held (file:line, date written) | cost | mechanism |
|---|---|---|---|---|---|
| 1 | 10-22 | Claimed a ~1.5x loop edge over RBM+PP+1 hop | results/rbmpp_6x6/runs/table_A.json:35 (917c1fc, 10-13): 5.57e-6 beats the loop's 8.4e-6 | 1 review round | overclaim against own number |
| 2 | 10-26 | Recorded hop-aware training as "PI: closed without a test" | delta_today.md:245 (10-26 16:00): exact 4x4 result, 79%/69% of the gap | unknown | misrecorded dead end |
| 3 | 10-26 | Local-product test run overnight (PI: "go ahead") and killed by the near-node pole | PLAN_ansatz.md:382 (f9618b5, 10-26 12:08): the product decoder divides by f | overnight GPU | cross-file record not connected |
| 4 | 10-27 | Step-back proposed FN-energy training of the guide; worker started | STATUS.md:754-785 (b9af0fc, 10-03): exactly that, 8x8 failed | 1 PI round (PI caught it) | did not search records |
| 5 | 10-27 | Wrote "copy loss is psi^2-weighted" diagnosis, gated a test | c2le_gtax.py l.426-464 (ebc0d4f, 10-26) | 1 test gated | diagnosis written without reading code |
| 6 | 11-04→14 | 6x6 competitor bar 2.65e-6 from a re-implementation, into deck v1 | delta_today.md:99 (b757202, 10-23), TRIED_IDEAS.md:230 (10-27): 2.3e-6 | 10 days, 1 deck | number labelled by wrong source |
| 7 | 11-04/05 | 8x8 sign trained/graded on proxy w_T (PI approved the design) | STORAGE_PROBLEM.md:8 (539e83a, 10-27): FN weighs pairs across the node | ~20 A40-h, 1 PI round | proxy metric, recorded lesson unused |
| 8 | 11-08 | T-SOFT1 target built from P_2 not P_1; kill fired, wrong mechanism written | PLAN_sign.md:954 (83f3424, 11-04) | idea nearly closed | killed on a mis-specified test |
| 9 | 11-10 | A40 racer ran 3.4 h after its twin had completed | delta_today.md:1556 (19e7c34, 10 Nov 15:32) | 24 A40-h | operational; PI cancel rule (audit_gpu:123) |
| 10 | 11-10 | Gate pooled a bit-identical duplicate: false 3.3σ headline | delta_today.md:1475 (3017fc5, 11-09) | 3.4 H100-h, 1 day | provenance unchecked / overclaim |
| 11 | 11-11 | T-CAP8 unpaired, resolution 1.4e-5 vs effect ≤ 4.5e-5 | PLAN_sign.md:1619 (11-11); PLAN_pfaffian.md:1942 (6510ba7, 11-05) | 9.3 A40-h | power not sized from records |
| 12 | 11-12 | Headline B arm despite recorded 3.8σ chain inconsistency | PLAN_pfaffian.md:2279 (bf14e58, 11-09) | 12.1 H100-h | recorded lesson ignored |
| 13 | 11-14 | Named the 1/P_1 term, composed remedies without L_fix | PLAN.md:105-112, 378-384; STORAGE_PROBLEM.md (10-27) | start of 2.5 days | no retrieval for candidates |
| 14 | 11-16 | Read PLAN.md, saw 2 KB of 90 KB, chose trust region within minutes | same | — | tooling: silent truncation |
| 15 | 11-16 | Closed asinh and B/(\|B\|+eps) on a freezing counterfactual | — (method flaw) | 2 ideas closed | killed on a biased test |
| 16 | 11-16 | Five step variants; step-back and Astra both stayed in the step frame | same as 13 | ~0.3 + 4.5 H100-h, 2.5 days, 3 sessions | frame lock-in |
| 17 | 11-17 | Lead's self-account partly false (step vs loss, GPU cost) | transcripts | 1 PI round | inaccurate self-report |

| 18 | 11-16 22:46 | Approved the clipped-guide grade (C'): it caps the output of a fit whose base parameters had moved the nodes | PLAN.md:385 (b820d58f, 10-27): "the factorised a_k e^r is the known handle (B10/B11)"; TRIED_IDEAS.md:82-83 (f5d5cae, 10-27) | 4.47 H100-h approved (runs/j1j2/r1p_clip_grade/LEAD_OK) | symptom patch; record not retrieved |
| 19 | 11-17 | Proposed an amplitude/Hellinger squared loss, "~60%, a few H100-h", before writing its gradient | the derivation: t^2 weighting barely stores small-amplitude corrections (Astra cj-5ca32ee74fb4, ASTRA_lfix.md:54, 66) | 1 Astra round | test proposed before the deciding derivation |
| 20 | 11-17 | Proposed L_fix at ~60% and wrote "log-free" into PLAN.md | gradient ~ 1/eps^2 at a spurious node, worse than the log loss's ln(eps)/eps (ASTRA_lfix.md:9-15) | 1 Astra round; PLAN.md corrected | test proposed before the deciding derivation; premise unchecked |

Rows 1-12 came from a records sweep by a helper agent; I spot-checked 9 of the cited lines and all matched. Rows 18-20 were sent
by the lead at the PI's request (11-17); I verified the Astra lines, TRIED_IDEAS B10/B11, PLAN.md:385 and LEAD_OK.

**Correction to the starting case (rows 18-20).** The brief, the lead and my first draft all took L_fix as "the log-free
alternative". It is not log-free: at a node the network moved, its gradient grows as 1/eps^2, faster than the log loss (ASTRA_lfix.md:9-15).
So "they forgot L_fix" is not the real miss. The real miss is the line right below it, in the same block: PLAN.md:385 (10-27) says
"the factorised a_k e^r is the known handle (B10/B11)". With B_k frozen, storage becomes plain regression of r on c f_J, with no 1/B
in the gradient (exact 4x4: 99.7%, TRIED_IDEAS B10; 8x8: out of memory after 2 steps, never finished, B11). One question from the PI ("is
B_{k+1} = B_k e^{c f_J} redundant?") reached it within one exchange. I accepted the brief's premise without checking it, which is
the same failure I am auditing.

## 3. Mechanisms
| mechanism | rows | count | would a mechanical rule/tool have caught it? |
|---|---|---|---|
| record existed, not retrieved or connected | 3, 4, 7, 12, 13, 14 | 6 | partly. Row 14: yes (size cap/truncation warning). Rows 4, 7, 13: only if the search covered STATUS.md / STORAGE_PROBLEM.md and was queried by the failing term. Rows 3, 12: needed judgment to connect |
| unchecked claim, provenance or self-report | 1, 5, 6, 10, 17 | 5 | rows 6, 10: yes (source/duplicate checks). Rows 1, 5, 17: judgment (read the code or number before writing) |
| idea closed on a weak or biased test, or misrecorded | 2, 8, 15 | 3 | no: seeing that a test cannot detect the effect is judgment. The 11-08 "diagnose before kill" rule existed and did not stop row 15 |
| frame lock-in through step-back and a second opinion | 16 | 1 (2.5 days) | no: step-back and Astra both ran as the rules require |
| test proposed with a cost and a confidence before the deciding derivation | 16, 18, 19, 20 | 4 | partly: a required line "gradient of this loss at a node the network moves: ..." before any cost or confidence would have stopped 19 and 20. Project CLAUDE.md point 1 ("mechanism before run", 10-28) already asks for this, and all four happened after it. Confidences of ~60% on ideas a few minutes of algebra refuted are also a calibration failure |
| spend sizing / operations | 9, 11 | 2 | yes: power check against recorded effect; auto-cancel of a twin |

**Rules already in place:** the global CLAUDE.md is 29.5 KB, with 52 imperative lines and 17 dated failure notes. Memory holds 54 feedback
files with 144 imperative lines, plus 24 skills. About 56 KB is loaded at every session start. Six rules targeting rows 13-16 existed
before 11-14: equation before switching (obeyed), grep TRIED_IDEAS (would have found nothing), run recall.sh (it does not search
STORAGE_PROBLEM.md, TRIED_IDEAS.md, LESSONS.md, FAILED_ROUTES.md, handoffs/ or STATUS.md), diagnose before kill (row 15
followed it), step back (ran, no effect), Astra below 70% (ran, agreed). "Cleared daily" is violated: the sessions behind rows
13-16 spanned 4 and 8 days. **The failures continued after the rules that target them. Most of those rules were obeyed, and
the one that was not would not have found the answer.** Rules are not the missing part. The missing parts are readable records, a search that reaches them,
and a check on what a test can detect.

**PI side, with evidence.** (a) The PI's own decision ("I thought we wanted to drop fitting with logs", 11-17 07:22) was never written down
as a decision: the record says "inconclusive". (b) Many record files exist by the PI's request (LESSONS, STATUS, FAILED_ROUTES,
TRIED_IDEAS, RESEARCH_MAP): 35 files, 2.8 MB. PLAN.md grew 3 → 90 KB without anyone enforcing its "concise" rule. (c) A new rule
after each failure: 17 dated notes, while failures continued. (d) Takeover lets method changes run between lead and angle with no
human check. On 11-16 the PI's lead-session messages were about quotable.py, confidence questions and a UI plugin, none about
the remedy. (e) PI-approved designs carried rows 3 and 7. The PI-only cancel rule left the row 9 racer running (24 A40-h).
(Astra disagrees on (d): the PI's unrelated messages are not a fault; the fault is the missing checkpoint. I accept that.)

## 4. Second opinion (Astra, gpt-6-astra xhigh, blind: catalogue only)
Job cj-753ac2bbb395, result /scratch/a/A.Otaifi/codex_jobs/cj-753ac2bbb395/result.md.
Astra's shares: **setup/process ~50%, agent ~40%, research difficulty ~10%. It finds no identifiable Opus-specific part** ("a
different-family model reinforced the same route in 16"). That is close to mine (40/40/10/10).

| point | Astra | me | where I land |
|---|---|---|---|
| deepest cause of rows 13-17 | an invalid comparison (row 15, freezing moves of the old loss) became an authoritative exclusion; later reviews never reopened it | the cure was not retrieved, and the lesson was stored as a story, not a design constraint | both; Astra's is the step that actually closed the door. I now rank it first and retrieval second |
| L_fix | "not a demonstrated cure": the 4x4 results were mixed and only warranted consideration | it should have been on the list | agree: the failure is leaving it off the list, not "L_fix would have worked" |
| PI's unrelated messages on 11-16 | not a fault; delegation should not need constant watching. The fault is that no checkpoint existed for a remedy choice | I listed them as a PI-side contribution | Astra is right; I drop them as a fault and keep the missing checkpoint |
| shares | cannot be measured from a selected, correlated catalogue | given as judgment | agree; the shares are opinion, ±15 |
| row 11 | an inconclusive pilot is not automatically a mistake | listed as a failure | fair; weak row |
| what helps | fewer prose rules, stronger operational controls (provenance, duplicate detection, power checks, truncation made explicit) | same direction | agree |

Astra's top recommendation, which I did not have: a compact **decision packet** before consequential runs, holding the governing
equation, implementation evidence, the strongest contrary result, prior attempts and unresolved assumptions. It also says second
opinions should be asked to **challenge exclusions** ("is this elimination argument valid?"), not to pick among the surviving options.

## 5. Recommendations (ranked)
| # | change | confidence it helps | cheap test |
|---|---|---|---|
| 1 | Make the state readable in one read, and store lessons as design constraints. PLAN.md ≤ 15 KB of current state (project CLAUDE.md point 4 already asks for one open question). Add one `CAUSES.md` (≤ 10 KB) keyed by symptom: each derived cause, the constraint it puts on the next design, every candidate cure on record, and the PI's decisions (e.g. "near-node storage: log loss singular → no log loss; candidate L_fix; PI 11-17"). Add a hook that warns when a read of a records file is truncated | 70% | Fresh Sonnet session, 5 questions whose answers sit in the records (incl. "what cures near-node storage loss?"), before and after; ~20 min |
| 2 | Make the search reach the answer. Extend recall.sh to every record file (TRIED_IDEAS, STORAGE_PROBLEM, LESSONS, FAILED_ROUTES, handoffs, STATUS.md). When a failing term is named, search by that term before composing any remedy; the hook can trigger on proposals | 60% | Replay row 13: run the new recall with the lead's own words ("log map", "node", "1/P_1", "loss") and check L_fix is in the first 15 hits |
| 3 | Closing an idea needs a stated detection power, and Astra checks the exclusion. One line: "this test can / cannot see effect X". Then send the elimination argument (not the pick) to Astra (Astra's point 4). Row 15's freezing model could not see sign crossings; row 8 had the same flaw | 55% | Blind-replay row 15 with Astra: does it reject "closed" before seeing the PI's objection? Apply the line to the last 10 closed TRIED_IDEAS rows and count reopenings |
| 4 | A human check at method switches, not at spending. Under takeover, a change of loss, ansatz or design family sends the PI 3 lines: options, including those from the records, and the pick. Spending stays with the lead | 55% | For two weeks, count catches the PI makes at the switch against catches made after the runs |
| 5 | Delete rules rather than add them. Halve CLAUDE.md + memory imperatives, and enforce clearing by mechanism (no session past 24 h or after one compaction) | 45% | Count rule-targeted failures per week for two weeks before and after; count compactions per decision |

Added after rows 18-20: no cost or confidence may be attached to a new loss or fit until its gradient at a node the network moves is
written out (2 lines). Today that check would have taken minutes and replaced three GPU tests. The most effective single intervention
in the whole record is the PI's plain reframing question ("is this redundant?"). The agent does not ask such questions itself; that
is the clearest LLM-side gap.

### The lead's proposed fix for "jumps to a test" (11-17), judged on the catalogue
| option | catches | misses | blocks useful work? |
|---|---|---|---|
| A: Stop hook, blocks a message with a cost or % unless a derivation file exists | 19, 20, maybe 18 (no file was written) | 13-16: derivation files existed (PLAN_pfaffian:2575, the 863fc55 counterfactual). The flaw was what they left out, which a presence check cannot see. Row 4: a new file would pass | yes: fires on every status report that carries a cost; you asked on 11-16 not to make things too restrictive |
| B: idea first as derivation + reduction, "undecided", test only after a reader | 3, 4, 13-16, 18, 19, 20 (~9 of 20), *if the card asks the right questions* (below) | 1, 2, 5-12 (provenance, statistics, operations) | one review round (~1 h of Astra) per new idea; no effect on grades or reruns |

Why B needs fixed content. Row 16 shows a reader who is asked to pick among the surviving options will pick one. The card must
answer three questions. (i) The failing term, as an equation. (ii) The idea's gradient at that term, including at a node the network
moves. (iii) What the idea reduces to, and recall hits for it. The reader (Astra or the PI) is asked to break (ii) and (iii), not to
choose. Replayed on 11-14, (ii) gives d asinh(B/s) = dB/sqrt(s^2+B^2), which is bounded at the node. That contradicts the "freezing"
counterfactual that closed asinh (row 15). (iii) would have pointed to B10/B11.
Lead's hypotheses, judged against the evidence. (1) "End each turn with something actionable": supported, since the 11-16 choice came about 1 minute
after the scores. (2) "Confidences not computed": supported (rows 19, 20). Part of the cause is the root CLAUDE.md §1, which
asks for "a rough confidence" on every idea and "the cheap experiment … with its cost". (3) "The rules reward running": the
project file replaced these rules on 10-28, and rows 16-20 came after that. (4) "A test costs me nothing": not testable from the records.
**Recommendation: B with the three-question card, plus removing the root rule's demand for a confidence and a cost on an idea not
yet derived. No new hook, or at most a narrow one on the first appearance of an idea.** About 55% that it cuts rows like 13-20.
Test: give a fresh session the 11-14 state with the card; check whether it reaches the bounded asinh gradient or B10/B11 (~30 min).

Not supported by evidence: that a different frontier model would avoid this. Astra, from another family, made the same step-frame
choice in row 16.

### Addendum (11-17, later): Astra as the reader while the PI is away, and the PI's point 9
The lead proposed Astra as the default card reader, enforced by extending tools/hooks/require_recall.py. It holds with four
changes. (1) A card is tied to its mechanism (answer ii). A variant with the same (ii) keeps the card, and after 2 failed
VERDICTs under one card the hook demands a new Astra job. As first written, all five 11-16 variants would have passed under the
trust-region card. (2) Astra gets the project directory read-only and searches the records itself, because the lead's own
search missed B10/B11. (3) Each objection gets a status: refuted (with its equation), accepted, or open, and an open objection
blocks the run. (4) The hook checks that the cited cj- job's task text contains the card path. When the Codex quota is out, a
blind worker reads the card instead, marked "same-family reader".

Point 9 of projects/j1j2/CLAUDE.md (theorist mode, PI 11-17), judged on the catalogue:
- What it does. It is a bright line with an exit only the PI can open, so it is more likely to hold than the judgment rules
  (point 1 did not hold). It covers the 4 test-before-derivation rows and part of the spend in 9-12. It is also rec. 4: a
  human check at the switch to testing.
- What it misses. It does nothing for the 14 rows on retrieval, unchecked claims and biased closing. Row 15, which closed
  asinh, was a paper test, not a run. Paper-only work makes such tests the main currency, so their bias matters more.
- What it risks. "One question held for days" is also how the trust-region frame held for 2.5 days on 11-16. Astra's review
  of a chunk must therefore be asked what already in the records answers it, and whether the frame is wrong, not only to
  check the algebra.

### Addendum: the escalation ladder (c8d75a1) and Anthropic's published guidance
- Ladder (paper -> data on disk -> run): agreed. Missing rung 0: search the records by the failing term before deriving
  (B10/B11 sat in PLAN.md:385). Rung 2 can grind too, so it keeps its written target number.
- Anthropic's docs, read 11-17: Opus 5.5 "tends to get to work quickly", and an explore-first instruction raised accuracy
  (prompting-claude-opus-5-5, multiapp section). Opus 5 "verifies its own work without being told to", and explicit
  verification instructions cause over-verification (prompting-claude-opus-5). Opus 5 "can also expand the scope". Prompts
  should use plain wording, because "CRITICAL/MUST" overtriggers. A prompt block "guides Claude and doesn't enforce anything",
  so a person should approve each risky call (best practices, payments).
- So a prompt alone cannot guarantee the ladder. The guarantee is a PreToolUse hook that refuses sbatch/srun/ssh-submit from
  any session, workers included, unless a PI-written approval file names the run. Agents get a permission deny on writes to
  that file.
