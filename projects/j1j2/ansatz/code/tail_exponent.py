#!/usr/bin/env python3
"""Tail exponent of the 8x8 FN local-energy spikes (Hill estimator) and the K run length for a 5e-6 error.
Existing data only (blocks.jsonl: el_max, el_min, el_med, el_top5 per block, in E/site units; E_mix.npy).
Usage: python3 tail_exponent.py [OUT_DIR]   (default /scratch/a/A.Otaifi/j1j2_runs/tail_exponent)
No per-walker E_L records exist in these dirs; the per-block top-5 gives per-walker order statistics instead."""
import json, sys, os, glob
import numpy as np
sys.path.insert(0, "/project/theorie/a/A.Otaifi/tools")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/a/A.Otaifi/j1j2_runs/tail_exponent"
os.makedirs(OUT, exist_ok=True)
ST = "/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1"
PR = "/scratch/a/A.Otaifi/j1j2_runs/r8x8_pair/out"
ARMS = {  # name: (dirs glob, has |u| factor)
    "K fresh": ([f"{PR}/K_{i}" for i in range(4)], True),
    "F": ([f"{PR}/F_{i}" for i in range(4)], "floor"),
    "K stage1": ([f"{ST}/K_theorie/out_r2/K_{i}" for i in range(4)], True),
    "E1": ([f"{ST}/E1/out/E1_{i}" for i in range(4)], True),
    "Eb4": ([f"{ST}/Eb4/out/Eb4_{i}" for i in range(4)], True),
    "Eb13": ([f"{ST}/Eb13/out/Eb13_{i}" for i in range(4)], True),
    "EJ4": ([f"{ST}/EJ4/out/EJ4_{i}" for i in range(4)], False),
    "EJ13": ([f"{ST}/EJ13/out/EJ13_{i}" for i in range(4)], False),
    "S1": ([f"{ST}/S1/out/S1_{i}" for i in range(4)], False),
    "B1": ([f"{ST}/B1/out/B1_{i}" for i in range(4)], False),
    "P0": ([f"{ST}/P0_theorie/out_r2/P0_{i}" for i in range(4)] + [f"{ST}/P0_theorie/out/P0_{i}" for i in range(4)], False),
}
KS = np.arange(5, 31)


def load_chain(d):
    rows = [json.loads(l) for l in open(d + "/blocks.jsonl")]
    burn = int(np.load(d + "/blocks.npz")["burn"])
    rows = rows[burn:]
    g = lambda k: np.array([r[k] for r in rows], float)
    c = dict(emix=g("emix") / 64.0 if abs(rows[0]["emix"]) > 5 else g("emix"), elmax=g("el_max"), elmin=g("el_min"),
             elmed=g("el_med"), top5=np.array([r["el_top5"] for r in rows], float), elvar=g("elvar"), wmax=g("wmax_share"))
    return c


def load_arm(dirs):
    return [load_chain(d) for d in dirs if os.path.exists(d + "/blocks.jsonl")]


def hill(x, ks=KS):
    x = np.sort(x[x > 0])[::-1]
    out = []
    for k in ks:
        if k + 1 > len(x): out.append(np.nan); continue
        out.append(1.0 / (np.mean(np.log(x[:k])) - np.log(x[k])))
    return np.array(out)


def samples(chains):
    """positive-excess samples for the four estimators; lower tail = mirror."""
    s = {}
    s["max_up"] = np.concatenate([c["elmax"] - c["elmed"] for c in chains])
    s["max_lo"] = np.concatenate([c["elmed"] - c["elmin"] for c in chains])
    s["mean_up"] = np.concatenate([c["emix"] - np.median(c["emix"]) for c in chains])
    s["mean_lo"] = np.concatenate([np.median(c["emix"]) - c["emix"] for c in chains])
    # per-walker upper tail: pool top-5 of each block (valid for k << n_blocks), excess over block median
    s["walker_up"] = np.concatenate([(c["top5"] - c["elmed"][:, None]).ravel() for c in chains])
    return s


def summ(a):
    a = a[np.isfinite(a)]
    med = np.median(a)
    ok = np.abs(a - med) < 0.15 * med
    return med, a.min(), a.max(), ok.sum()


def iat(x, c=5.0):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    tau = np.cumsum(ac) - 0.5
    for m in range(1, n):
        if m >= c * tau[m]: return max(tau[m], 0.5)
    return max(tau[-1], 0.5)


# ---------------------------------------------------------------- synthetic (broken version of the estimator test)
def synth(a, N, rng, M=256, kind="pareto"):
    """returns dict of the same four samples for N blocks of M walkers; heavy-tail index a."""
    if kind == "pareto":
        Y = rng.random((N, M)) ** (-1.0 / a)
    elif kind == "gauss_body":  # N(0,1) body, one Pareto(a) spike scale 3 per ~M walkers
        Y = rng.standard_normal((N, M))
        sp = rng.random((N, M)) < 1.0 / M
        Y[sp] = 3.0 * rng.random(sp.sum()) ** (-1.0 / a)
    elif kind == "gauss":
        Y = rng.standard_normal((N, M))
    med = np.median(Y, axis=1)
    mx = Y.max(1) - med
    srt = np.sort(Y, axis=1)[:, -5:]
    mean = Y.mean(1)
    return dict(max_up=mx, mean_up=mean - np.median(mean), walker_up=(srt - med[:, None]).ravel())


def synth_table(a, N, kind, reps=200, seed=1):
    rng = np.random.default_rng(seed)
    res = {k: [] for k in ("max_up", "mean_up", "walker_up")}
    for _ in range(reps):
        s = synth(a, N, rng, kind=kind)
        for k in res: res[k].append(np.nanmedian(hill(s[k])))
    return {k: (np.median(v), np.percentile(v, 16), np.percentile(v, 84)) for k, v in res.items()}


if __name__ == "__main__":
    data = {n: load_arm(d) for n, (d, _) in ARMS.items()}
    R = {}
    for n, ch in data.items():
        s = samples(ch)
        R[n] = dict(nblocks=[len(c["emix"]) for c in ch], N=int(sum(len(c["emix"]) for c in ch)), curves={k: hill(v) for k, v in s.items()},
                    sample={k: v for k, v in s.items()})
    np.save(OUT + "/hill_curves.npy", {n: R[n]["curves"] for n in R}, allow_pickle=True)
    lines = []
    for n in R:
        row = f"{n:9s} N={R[n]['N']:4d} "
        for k in ("max_up", "max_lo", "mean_up", "mean_lo", "walker_up"):
            m, lo, hi, nk = summ(R[n]["curves"][k]); row += f"| {k} {m:5.2f} [{lo:4.2f},{hi:5.2f}] k_ok {nk:2d} "
        lines.append(row); print(row)
    # synthetic recovery
    print("SYNTHETIC (median Hill a over k=5..30; [16%,84%] over 200 replicas)")
    syn = {}
    for kind in ("pareto", "gauss_body"):
        for a in (2.0, 3.0):
            for N in (564, 880):
                t = synth_table(a, N, kind); syn[(kind, a, N)] = t
                print(kind, a, N, {k: tuple(round(x, 2) for x in v) for k, v in t.items()})
    t = synth_table(2.0, 880, "gauss"); print("gauss (no tail)", {k: tuple(round(x, 2) for x in v) for k, v in t.items()})
    json.dump({f"{k[0]}_a{k[1]}_N{k[2]}": v for k, v in syn.items()}, open(OUT + "/synthetic.json", "w"), indent=1, default=float)
    # K statistics
    print("K RUN LENGTH")
    Kst = {}
    for n in ("K fresh", "K stage1"):
        ch = data[n]
        sd = [c["emix"].std(ddof=1) for c in ch]; tau = [iat(c["emix"]) for c in ch]
        N = sum(len(c["emix"]) for c in ch); mean = np.mean(np.concatenate([c["emix"] for c in ch]))
        sdp = np.sqrt(np.mean(np.square(sd))); taup = np.mean(tau)
        chm = [c["emix"].mean() for c in ch]
        fifths = [np.concatenate([c["emix"] for c in ch]).mean()]
        print(n, "N", N, "mean", mean, "sd/block", sd, "tau", tau, "chain means", chm, "scatter err", np.std(chm, ddof=1) / 2,
              "tau-err", sdp * np.sqrt(2 * taup / N))
        Kst[n] = dict(N=N, sd=sdp, tau=taup, mean=mean, err_tau=sdp * np.sqrt(2 * taup / N), err_scatter=np.std(chm, ddof=1) / 2)
    allK = data["K fresh"] + data["K stage1"]
    sd = np.sqrt(np.mean([c["emix"].var(ddof=1) for c in allK])); tau = np.mean([iat(c["emix"]) for c in allK])
    Kst["K pooled"] = dict(sd=sd, tau=tau, N_naive=2 * tau * sd ** 2 / 5e-6 ** 2)
    print("K pooled", Kst["K pooled"])
    # error-of-error: block bootstrap of the variance estimator at the observed N, scaled as N^(2/a-1)
    rng = np.random.default_rng(3)
    x = np.concatenate([c["emix"] - c["emix"].mean() for c in data["K fresh"]])
    Nobs = len(x); bs = [np.var(rng.choice(x, Nobs), ddof=1) for _ in range(2000)]
    d_obs = np.std(bs) / np.mean(bs)
    print("bootstrap rel sd of sigma^2 at N", Nobs, d_obs, "kurtosis", ((x - x.mean()) ** 4).mean() / x.var() ** 2)
    Kst["d_obs"] = d_obs; Kst["Nobs"] = Nobs
    json.dump(Kst, open(OUT + "/K_runlength.json", "w"), indent=1, default=float)
    np.save(OUT + "/_summary_lines.npy", np.array(lines))

    # ---- run length: naive (finite variance) and with the error of the error
    pooled = Kst["K pooled"]; sdK, tauK = pooled["sd"], pooled["tau"]
    N0 = 2 * tauK * sdK ** 2 / 5e-6 ** 2
    rows = []
    for a in (2.0, 2.35, 3.0):
        d = lambda N: d_obs * (N / Nobs) ** (2.0 / a - 1.0) if a < 4 else d_obs * (N / Nobs) ** -0.5
        N = N0
        for _ in range(50): N = N0 * (1 + 1.645 * d(N))
        rows.append((a, d(N0), N)); print(f"a={a}: delta(N0)={d(N0):.3f}  N_cons={N:.0f} blocks = {N * 6.8 / 3600:.2f} H100-h")
    print(f"N_naive={N0:.0f} blocks = {N0 * 6.8 / 3600:.2f} H100-h; burn +20/chain")
    Kst["runlength"] = dict(N_naive=N0, H100h_naive=N0 * 6.8 / 3600, cons=[dict(a=a, delta=d, N=N, H100h=N * 6.8 / 3600) for a, d, N in rows])
    json.dump(Kst, open(OUT + "/K_runlength.json", "w"), indent=1, default=float)
    # K fresh drift check in fifths (pooled over chains in time order)
    for n in ("K fresh", "K stage1"):
        for c in data[n]:
            f = np.array_split(c["emix"], 5); print(n, "fifths", np.round([x.mean() for x in f], 7))

    # ---- figure
    import paperstyle as ps
    import matplotlib.pyplot as plt
    ps.apply()
    fig, axs = ps.panels(3, width=7.0, height=2.3, wspace=0.28)
    cols = {"K fresh": 0, "K stage1": 1, "E1": 2, "Eb4": 3, "Eb13": 4, "P0": 0, "B1": 1, "EJ4": 2, "EJ13": 3, "S1": 4, "F": 5}
    labs = {"K fresh": r"$K$", "K stage1": r"$K_{\rm s1}$", "E1": r"$E_1$", "Eb4": r"$E_{b4}$", "Eb13": r"$E_{b13}$", "P0": r"$P_0$", "B1": r"$B_1$",
            "EJ4": r"$E_{J4}$", "EJ13": r"$E_{J13}$", "S1": r"$S_1$", "F": r"$F$"}
    ks = KS
    for ax, group in ((axs[0], ("K fresh", "K stage1", "E1", "Eb4", "Eb13")), (axs[1], ("P0", "B1", "EJ4", "EJ13", "S1"))):
        for n in group:
            i = cols[n]; kw = dict(ls="--") if ax is axs[1] else {}
            ln = ps.series(ax, ks, R[n]["curves"]["max_up"], None, i, label=labs[n], ms=2.2, markevery=3, fmt=ps.MARKERS[i] + ("--" if ax is axs[1] else "-"))
    rng = np.random.default_rng(7)
    for a, i in ((2.0, 0), (3.0, 1)):
        H = np.array([hill(synth(a, 564, rng)["max_up"]) for _ in range(300)])
        lo, md, hi = np.percentile(H, [16, 50, 84], axis=0)
        axs[2].fill_between(ks, lo, hi, color=ps.COLORS[2 + i], alpha=0.25, lw=0); axs[2].plot(ks, md, color=ps.COLORS[2 + i], lw=0.8)
    ps.series(axs[2], ks, R["K fresh"]["curves"]["max_up"], None, 0, label=labs["K fresh"], ms=2.2, markevery=3)
    for ax in axs:
        ax.axhline(2, color=ps.GRAY, lw=0.6, ls="--", zorder=0); ax.axhline(3, color=ps.GRAY, lw=0.6, ls="--", zorder=0)
        ax.set_ylim(0, 6); ax.set_xlabel(r"$k$"); ax.set_xticks([5, 10, 20, 30])
    axs[0].set_ylabel(r"Hill $\hat a(k)$")
    for ax, t in zip(axs, "abc"): ps.tag(ax, t)
    h0, l0 = axs[0].get_legend_handles_labels(); h1, l1 = axs[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=10, frameon=False, columnspacing=1.0, handlelength=1.4, handletextpad=0.3)
    ps.save(fig, OUT + "/hill_plot.pdf")
