#!/usr/bin/env python3 -I
"""Apply the amplitude lead's DELETE verdicts (2026-12-01) to classify.tsv and the grep rule.

Rule from the amp lead: a file whose full path (or whose directory, at depth >= 2 below the run root, or its distinctive
basename) appears in code under ansatz/code or experiments is KEEP when the hitting tool is live; here every code hit is
reported and counted as KEEP unless the amp lead has named the group as DELETE knowing the hit (c2_t0b_6x6/tables).
Output: a TSV of paths that pass (>= 7 d, no code hit), and a summary of every group with the hitting code files.
"""
import os, re, sys, glob, collections

CODE = []
for base in ["/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2", "/project/theorie/a/A.Otaifi/Chatty/projects/j1j2"] + \
           glob.glob("/project/theorie/a/A.Otaifi/Chatty/wt_*/projects/j1j2") + glob.glob("/scratch/a/A.Otaifi/tmp/wt_*/projects/j1j2"):
    for sub in ("ansatz", "experiments", "cluster", "scripts"):
        for dp, dn, fn in os.walk(os.path.join(base, sub)):
            for f in fn:
                if f.endswith((".py", ".sh", ".sbatch")):
                    CODE.append(os.path.join(dp, f))
TEXT = {}; SEEN = set()
for p in CODE:
    try:
        t = open(p, errors="ignore").read()
    except OSError:
        continue
    key = (os.path.basename(p), hash(t))      # worktree copies of the same file count once
    if key in SEEN: continue
    SEEN.add(key); TEXT[p] = t
print(f"code files {len(TEXT)}", file=sys.stderr)

# group label -> (root-relative prefix test, keep-exceptions, min size MB, explicit override of code hits)
def grp(root, rel):
    top = rel.split("/")[0]
    if root.endswith("ansatz_runs"):
        if top == "pfaffian_8x8_r1": return None                       # amp: KEEP
        if top == "pfaffian_8x8build": return None                     # not named by amp: left for the amp lead
        if top.startswith("pfaffian_"): return "1 pfaffian_* round tables", False
        if top == "c2_t0b_6x6": return "2 c2_t0b_6x6/tables", True      # amp: DELETE knowing test_theta2_calib reads it
        if top == "consol_6x6":
            parts = rel.split("/")
            if parts[1:3] == ["ref2hop", "W"] or parts[1:2] == ["round2"] and parts[2:3] == ["moments"] or \
               (len(parts) > 2 and parts[1] == "ref2hop" and parts[2] in ("NNd7", "NNz", "R", "R5", "W")):
                return "3 consol_6x6 ref2hop{W,NNd7,NNz,R,R5}, round2/moments", False
            return None
        if top in ("paired_fn", "rangelimit_6x6") or top.startswith("arch_"):
            return "7 paired_fn/rangelimit_6x6/arch_* bulk", False
        return None
    if root.endswith("/Chatty/runs"):
        if top == "archive" and rel.split("/")[1:2] == ["chatty_signlearn"]: return "5 archive/chatty_signlearn bulk", False
        if top == "compress6":
            return None if rel == "compress6/runs/refresh_17409419/s2.npy" else ("7 compress6 (not s2.npy)", False)
        if top == "signs8": return "7 signs8", False
        if top == "rbmpp6": return "7 rbmpp6 bulk", False
        return None
    return None


CACHE = {}


def hits(root, rel):
    parts = rel.split("/")
    run = [p for p in [os.path.basename(root)]]
    found = set()
    cands = []
    if len(parts) > 2:                                   # the file's own directory (not shallower ancestors) ...
        cands.append("/".join(parts[:-1]) + "/")
    cands.append("/".join(parts))                        # ... and its full path; tests use the run-relative path
    base = parts[-1]
    if len(base) > 14 and base not in ("la_table.npy", "params.clone.h5"):
        cands.append(base)
    for c in cands:
        if c not in CACHE:
            CACHE[c] = {os.path.basename(p) for p, t in TEXT.items() if c in t}
        found |= CACHE[c]
    return sorted(found)


rows = []
for l in list(open(sys.argv[1]))[1:]:
    gb, age, root, rel, st = l.rstrip("\n").split("\t")
    if "young" in st: continue
    g = grp(root, rel)
    if g is None: continue
    label, override = g
    mb = float(gb) * 1000
    if label.startswith("5"):
        pass  # amp: keep files under 1 MB; classify only lists >= 20 MB, the 1-20 MB files are added by hand below
    h = [] if override else hits(root, rel)
    rows.append((label, float(gb), float(age), root + "/" + rel, h))


# ---- sign angle's DELETE verdicts (2026-12-01), globs; all files >= 1 MB and >= 7 d ----
import time, fnmatch
NOW = time.time()
SA = "/scratch/a/A.Otaifi/ansatz_runs"; PJ = "/project/theorie/a/A.Otaifi/runs/j1j2"
SIGN = [("S1 sign_strong s0/r chunk_*.npz", PJ, "sign_strong/s0/r", "chunk_*.npz"),
        ("S4 sign_scale/val6 samples.npz", SA, "sign_scale/val6", "samples.npz"),
        ("S4 sign_scale/r8iw/labels", SA, "sign_scale/r8iw/labels", "*"),
        ("S4 sign_scale/m6 neighbours.npz", SA, "sign_scale/m6", "neighbours.npz"),
        ("S4 sign_deep/data", SA, "sign_deep/data", "*"),
        ("S4 sign_gate/out", SA, "sign_gate/out", "*"),
        ("S4 sign_soft2/grade npz", SA, "sign_soft2/grade", "*.npz"),
        ("S4 sign_s2b/runs_pc2 logits.npy", SA, "sign_s2b/runs_pc2", "logits.npy")]
for label, root, sub, pat in SIGN:
    for dp, dn, fn in os.walk(os.path.join(root, sub)):
        for f in fn:
            fp = os.path.join(dp, f)
            if os.path.islink(fp) or not fnmatch.fnmatch(f, pat): continue
            st = os.stat(fp)
            if st.st_size < 1_000_000 or (NOW - st.st_mtime) / 86400 < 7: continue
            rel = os.path.relpath(fp, root)
            rows.append((label, st.st_blocks * 512 / 1e9, (NOW - st.st_mtime) / 86400, fp, hits(root, rel)))

summ = collections.defaultdict(lambda: [0, 0.0, 0, 0.0, collections.Counter()])
with open(sys.argv[2], "w") as o:
    for label, gb, age, p, h in rows:
        s = summ[label]
        if h:
            s[2] += 1; s[3] += gb
            for x in h: s[4][x] += 1
        else:
            s[0] += 1; s[1] += gb
            o.write(f"{p}\tLow-approved-by-amp\t{label}\t{os.path.dirname(p)}\n")
for k in sorted(summ):
    s = summ[k]
    print(f"{k:60s} pass {s[0]:4d} files {s[1]:7.2f} GB | code-hit KEEP {s[2]:4d} files {s[3]:6.2f} GB  hits: {dict(s[4].most_common(8))}")
