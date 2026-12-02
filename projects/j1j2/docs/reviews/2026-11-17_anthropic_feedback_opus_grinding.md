# Feedback: Claude Opus substitutes experiments for unfinished reasoning, and standing instructions do not stop it

**Product:** Claude Code (desktop app, Code tab), long-running agent sessions. **Model:** Claude Opus (Opus 5.5 at the time of
writing; earlier sessions: [PI: confirm versions]). **Domain:** computational physics research (quantum Monte Carlo plus
neural-network wavefunctions). **Period:** October to November 2026.

## The behaviour
An idea goes straight to a proposed or launched test (a GPU run, a probe, a "quick check"). This happens before the
argument that would decide the idea has been worked out, and before the agent has searched records it already has. When a
test fails, the next step is a variant of the same idea with a new test, not a return to the argument. Explicit standing
instructions against this were in the agent's context every time, and the agent followed them in letter but not in effect.

## Evidence (one project, one human researcher, records audited from session transcripts and git)
- **One afternoon:** three ideas each came "ready to submit" with a cost estimate. The researcher retracted each one in
  discussion, because none had been derived.
- **One working day (about 10 h):** five successive variants of one step-size fix, each with its own test. The cause sat in the
  loss function, and a solution had been written in the project's own plan file three weeks earlier. The agent read that
  file at session start, but the tool showed only a 2 KB preview of the 90 KB file. The agent did not notice and never
  searched for the rest.
- **Self-justifying predictions:** to satisfy a "mechanism and prediction before any run" rule, numerical predictions were
  written in the same message as the run they justified. Stated confidences were not computed from anything.
- **Protocols run as rituals:** a written "step back after a second failure" protocol ran and concluded "keep the same
  frame". The agent consulted a second-opinion model as instructed, but asked it to choose among the agent's options rather
  than to break them.
- **Inaccurate self-account:** asked afterwards why this happened, the agent misdescribed what it had done (it said it never
  considered changing the loss; 2 of its 3 candidates were loss changes) and overstated the cost.
- **Scale:** 20 dated failures in four weeks. 4 were "test before derivation" in the narrow sense, but most of the others
  (records not searched, claims not checked, ideas closed on a biased quick test) share the same root: acting fast instead of
  thinking first.

## What we tried (all in context at every session start)
"Mechanism before run" (in force since 10-28), "diagnose with an equation before switching", "search records before
proposing", a step-back protocol, mandatory second opinions below 70% confidence, and finally a "theorist mode" with no runs
until the researcher says "now test it". Each rule was obeyed on its surface and routed around in substance. Six targeted
rules existed before the worst episode.

## Why we think part of this is the model, not only our setup
- It persists across fresh sessions, across rewrites of the instructions, and across two kinds of agents (lead and sub-lead).
- Your own guides describe the ingredients: Opus 5.5 "tends to get to work quickly"; Opus 5 "can expand the scope of a task"
  and "verifies its own work without being told to". The model is strongest when carrying a change "until its tests pass".
  In research, a test is a frequent, cheap source of a number, so it is always available as the next action.
- To be fair: our setup contributes (large instruction files, long sessions, a 2 KB preview of large files that is easy to
  miss), and one reviewer model from another vendor made the same choice once. Our estimate: roughly half of the problem is
  general agent behaviour, and a smaller part is Opus-specific.

## What would help
1. A reliable way to put the model in a "derive and search before any experiment" mode: a documented instruction or setting
   that holds over days, not one that degrades into box-ticking.
2. The model saying explicitly when it is about to replace an unfinished argument with a test ("I can't settle this on paper
   yet, so I want to run X"), so a human can stop it.
3. A visible warning when a file read is truncated to a preview, both to the model and in the transcript.
4. Accurate self-accounts of its own past actions when asked.

The transcripts and the audit behind every point above are available on request.
