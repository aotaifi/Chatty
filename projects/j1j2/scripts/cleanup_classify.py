#!/usr/bin/env python3 -I
"""Classify bulk files of the j1j2 amplitude lead's run trees for cleanup (2026-12-01).

Reads: the file system (stat of each real path) and the project's text records.
Writes: a TSV, one row per file >= --min-mb and >= 7 days old, with the reason it is protected
(or 'free' when no rule protects it). The manifest is written from this by hand after reading it.
Rule for a citation (CLAUDE.md section 6 / cleanup skill): reports, PLAN*, STATUS, README, STORAGE_PROBLEM,
TRIED_IDEAS, code and launchers count; delta_today.md and cleanup_* files list everything and prove nothing.
A file is cited when a cited path covers its own path or its parent directory at depth >= 2 below the run
root, or its distinctive basename appears. A cite of only the run name (depth 1) protects the run's records,
not its bulk arrays.
"""
import os, re, sys, time, glob, argparse, subprocess

ROOTS = [
    ("/scratch/a/A.Otaifi/ansatz_runs", 1),
    ("/project/theorie/a/A.Otaifi/runs/j1j2", 1),
    ("/project/theorie/a/A.Otaifi/Chatty/runs", 1),
]
CORPUS = ["/project/theorie/a/A.Otaifi/Chatty/projects/j1j2",
          "/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2"] + \
         glob.glob("/project/theorie/a/A.Otaifi/Chatty/wt_*/projects/j1j2") + \
         glob.glob("/scratch/a/A.Otaifi/tmp/wt_*/projects/j1j2") + \
         ["/project/theorie/a/A.Otaifi/Chatty/tools", "/project/theorie/a/A.Otaifi/Chatty/admin"]
EXT = (".md", ".py", ".sh", ".sbatch", ".json", ".tex", ".txt", ".slurm", ".yaml", ".yml")
SKIP_NAME = ("delta_today", "cleanup_", "cleanup_scan")
GENERIC = {"la_table.npy", "pool.npz", "samples.npz", "results.json", "params.clone.h5", "meta.json", "best.npz",
           "tab.npy", "table.npy", "feat.npy", "fJ.npy", "F.npy", "W.npy", "B.npy", "HB.npy", "moments.npz"}


def corpus_text():
    chunks, n = [], 0
    for base in CORPUS:
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in (".git", "__pycache__", "node_modules")]
            for f in fn:
                if not f.endswith(EXT) or any(s in f for s in SKIP_NAME):
                    continue
                p = os.path.join(dp, f)
                try:
                    if os.path.getsize(p) > 20_000_000:
                        continue
                    chunks.append(open(p, errors="ignore").read()); n += 1
                except OSError:
                    pass
    return "\n".join(chunks), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-mb", type=float, default=20)
    ap.add_argument("--min-age", type=float, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text, n = corpus_text()
    print(f"corpus {n} files, {len(text)/1e6:.1f} MB", file=sys.stderr)
    now = time.time()
    cache = {}

    def cited(s):
        if s not in cache:
            cache[s] = s in text
        return cache[s]

    rows = []
    for root, _ in ROOTS:
        for dp, dn, fn in os.walk(root):
            for f in fn:
                p = os.path.join(dp, f)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if os.path.islink(p) or st.st_size < a.min_mb * 1e6:
                    continue
                age = (now - st.st_mtime) / 86400
                rel = os.path.relpath(p, root).split("/")
                reason = []
                if age < a.min_age:
                    reason.append("young")
                # deepest cited prefix of the relative path, depth counted in components below the run root
                deepest = 0
                for k in range(2, len(rel) + 1):
                    if cited("/".join(rel[:k])):
                        deepest = k
                    else:
                        # allow variable-spliced forms: also test without the run name, last two comps
                        pass
                if deepest >= len(rel) - 1 and deepest >= 2:
                    reason.append(f"cited_depth{deepest}")
                elif f not in GENERIC and cited(f):
                    reason.append("basename_cited")
                rows.append((st.st_blocks * 512 / 1e9, age, root, "/".join(rel), ";".join(reason) or "free"))
    with open(a.out, "w") as o:
        o.write("GB\tage_d\troot\trel\tstatus\n")
        for r in sorted(rows, reverse=True):
            o.write(f"{r[0]:.3f}\t{r[1]:.1f}\t{r[2]}\t{r[3]}\t{r[4]}\n")
    free = sum(r[0] for r in rows if r[4] == "free")
    print(f"{len(rows)} files, total {sum(r[0] for r in rows):.1f} GB, free {free:.1f} GB", file=sys.stderr)


main()
