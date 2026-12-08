#!/usr/bin/env python3
"""cycle6_lagged_r1.py MODE ARMDIR DATADIR, MODE in unlagged | lagged | brokenE  (copy of cycle5r.py; lagged-R1 test, docs/theory/2026-11-26_resting_energy.md
'THE NEIGHBOUR-SUM SIGN AT THE COST OF THE LANCZOS SIGN'). unlagged = cycle5r.py's rule (R1 on lG = amplitude after round k's Lanczos factor, under s2, own s2 line search).
lagged: round k flips x of the previous round's sign S_{k-1} (S_{-1} = s2) iff E_L[S_{k-1} A_k](x) = Hxx + VA - SK > Hxx, A_k the stored table at the end of round k-1, no Lanczos factor.
brokenE: same but threshold the global energy E[S_{k-1} A_k] instead of Hxx. Original docstring follows.
cycle5r.py ARM(R1r) ARMDIR DATADIR : cycle3.py with arm R1r = sign REGATED EACH ROUND (STORAGE_PROBLEM.md 'R1 SIGN FROM THE STORED AMPLITUDE IN THE CYCLE, REGISTERED').
Round k = 0,1,2 with start table A_k (A_0 = chi_6): (1) round_map's line search on A_k under s2 (alpha_k, E'_k; one memoized K,Vm build for s2), (2) VK = VA/SK on lG(A_k, alpha_k) under s2,
S_k = s2 (1 - 2 [VK > 1]) with the SK=0 repair of build_grade.py, (3) round k under S_k via run_round (round_map.py unmodified) -> A_{k+1}.
Known cases: round-0 s2 line search reproduces cycle1 arm B map1 (alpha, E', grid); S_0 == build's S_R1 bit for bit (md5). Broken: S_0's round-0 N differs from s2's (B's).
The q0r.py machinery segment is byte-identical to cycle3.py / cycle2.py; the rounds segment is new (gate.py reports it)."""
import os, sys, json, time, hashlib, runpy, gc, traceback
sys.dont_write_bytecode = True
import numpy as np
ARM, RUN, DAT = sys.argv[1], sys.argv[2], sys.argv[3]; MODE = ARM; assert MODE in ('unlagged', 'lagged', 'brokenE')
DAT = f'{DAT}/arm{ARM}'; os.makedirs(DAT, exist_ok=True); os.makedirs(RUN, exist_ok=True)
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code'; sys.path.insert(0, CODE)
import bond_split as BS
import delta0 as D0M
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'
Q0R = '/scratch/a/A.Otaifi/ansatz_runs/sign_q0r/q0r.py'; RMAP = f'{WT}/round_map.py'; GF = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/grade_fine.py'
PSI = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
S2P = '/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/refresh_17409419/s2.npy'
SD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/signdepth'; TCHI = f'{SD}/T_s2_chi_6.npy'; TA6 = f'{SD}/T_s2_A_6.npy'
SCR = os.environ.get('CYCLE3_SIGNDIR', '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1'); SIGNS = dict(R1=f'{SCR}/S_R1.npy')
BUILDJ = os.environ.get('CYCLE3_BUILDJSON', '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle5_r1/build/result_build.json')
ARMA = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle1/armA/result_arm.json'; ARMB = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle1/armB/result_arm.json'
ARMB_MAP1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle1/armB/map1/round_map.json'
CHI6 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
A6 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/exact/map6/lA_next.npy'
NNZ = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNz'; X1FINE = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/x1fine/grade_fine.json'
MAP6J = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/exact/map6/round_map.json'
NROUNDS = 3; MU2_MIN = 1e-10
SMOKE = os.environ.get('CYCLE3_SMOKE') == '1'
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
OUT = f'{RUN}/result_arm.json'
res = dict(arm=ARM, host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), E0=BS.E0, SMOKE=SMOKE, known={}, rounds=[], notes=[], gate_failures=[],
           code_sha256={p: sha(p) for p in (os.path.abspath(__file__), Q0R, RMAP, GF, f'{CODE}/bond_split.py', f'{CODE}/delta0.py', f'{WT}/bond_split.py', f'{WT}/delta0.py')},
           input_md5={k: md5(p) for k, p in dict(s2=S2P, T_s2_chi_6=TCHI, T_s2_A_6=TA6, chi_6=CHI6, A_6=A6, S_R1_build=SIGNS['R1']).items()})
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUT + '.tmp', 'w'), indent=1, default=float); os.replace(OUT + '.tmp', OUT)
def stop(msg, code):
    res['status'] = msg; dump(); log(f'VERDICT_CYCLE1 arm {ARM} FAILED {msg}'); sys.stdout.flush(); os._exit(code)
assert res['code_sha256'][Q0R] == '713fface7570193bb276670b83004ed07a590cb20e8ac36ab539c20a222c027d', 'q0r.py changed'
assert res['code_sha256'][f'{CODE}/bond_split.py'] == res['code_sha256'][f'{WT}/bond_split.py'] and res['code_sha256'][f'{CODE}/delta0.py'] == res['code_sha256'][f'{WT}/delta0.py']
dump()
# ------------------------------------------------------------------ q0r.py machinery, exec'd verbatim (as signdepth.py)
qs = open(Q0R).read().split('\n')
def li(pfx): return [i for i, l in enumerate(qs) if l.startswith(pfx)][0]
seg = [qs[li('R = 65536')], qs[li("n = np.load(f'{BS.CSRD}/norb.npy')")], qs[li('p0ed = ')]] + qs[li("t1 = np.load(f'{BS.TAB}/nb_J1.npy'"):li('def fJ_of')]
Q = dict(np=np, BS=BS, D0M=D0M, time=time, log=log, res=res, FLOOR=[1e-15], T0=T0, SLD='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle6_lagged/sld')   # p0.npy deleted by cleanup 2026-12-01; shim: p0 = n psi0^2 from the ED table (only feeds an unused q0r grader)
exec('\n'.join(seg), Q)
n, D, Hv, ip, lanczos_step, efn_q0r = (Q[k] for k in ('n', 'D', 'Hv', 'ip', 'lanczos_step', 'efn'))
log('q0r machinery loaded')
z = np.load(PSI); amp = z['amp'].astype(np.float64); assert np.array_equal(z['orbit'].astype(np.float64), n) and abs(float(z['E0']) - BS.E0) < 1e-9; del z
apsi = np.abs(amp); la_psi = np.log(apsi); sg_psi = np.sign(amp); w_psi = n * apsi ** 2; w_psi /= w_psi.sum(); del amp
S2 = np.load(S2P).astype(np.float64)
# ------------------------------------------------------------------ build memo and efn_vec memo (as signdepth.py)
_build = BS.build; CUR = {}
def kset(sig):
    h = hashlib.sha1((np.asarray(sig) > 0).tobytes()).hexdigest()
    if CUR.get('h') != h:
        CUR.clear(); gc.collect(); t = time.time(); K, Vm, D0 = _build(n, np.asarray(sig, dtype=np.float64)); CUR.update(h=h, K=K, Vm=Vm, D0=D0); log(f'built K,Vm for sign {h[:10]} {time.time() - t:.0f}s')
    return CUR['K'], CUR['Vm'], CUR['D0']
BS.build = lambda n_, s_: kset(s_)
_efn_vec = D0M.efn_vec; MEMO = dict(on=False, cache={}, hits=0, calls=0)
def efn_vec_memo(K, Vm, D0, n_, la, tol=1e-6, maxit=60):
    if not MEMO['on']: return _efn_vec(K, Vm, D0, n_, la, tol=tol, maxit=maxit)
    MEMO['calls'] += 1; key = (CUR['h'], hashlib.sha1(np.ascontiguousarray(la).tobytes()).hexdigest(), tol, maxit)
    if key in MEMO['cache']: MEMO['hits'] += 1; return dict(MEMO['cache'][key]), None
    r, v = _efn_vec(K, Vm, D0, n_, la, tol=tol, maxit=maxit); MEMO['cache'][key] = dict(r); return r, v
D0M.efn_vec = efn_vec_memo
if SMOKE:
    import scipy.sparse as sp
    _build = lambda n_, s_: (sp.csr_matrix((D, D)), sp.csr_matrix((D, D)), np.zeros(D))
    _efn_vec = lambda K, Vm, D0, n_, la, tol=1e-6, maxit=60: (dict(E=BS.E0 + 1e-4 * np.random.rand(), dE_site=1e-6 * np.random.rand(), E_guide_var=BS.E0 + 1.0, iters=1, res=1e-10), np.ones(D))
def run_round(sign_path, start, outdir):
    """round_map.py unmodified, sign = sign_path."""
    old = BS.S2; BS.S2 = sign_path; argv = sys.argv; sys.argv = [RMAP, start, outdir]; MEMO['on'] = True; h0, c0 = MEMO['hits'], MEMO['calls']; t = time.time()
    try: g = runpy.run_path(RMAP, run_name='__main__'); del g
    finally: BS.S2 = old; sys.argv = argv; MEMO['on'] = False; gc.collect()
    rj = json.load(open(f'{outdir}/round_map.json')); assert rj['status'] == 'DONE'
    log(f'round map {outdir}: alpha {rj["alpha_start"]} N_start {rj["N_start"]:.6e} N_out {rj["N_out"]:.6e} memo hits {MEMO["hits"] - h0}/{MEMO["calls"] - c0} {time.time() - t:.0f}s')
    return rj, dict(memo_hits=MEMO['hits'] - h0, solves=MEMO['calls'] - c0, sec=time.time() - t)
gsrc = open(GF).read(); G = dict(np=np, C=WT, n=n, D=D); exec(gsrc[gsrc.index('def Hmag'):gsrc.index('la = np.load(TABLE)')], G)
def wrong_mask(S):
    d = S != sg_psi
    if w_psi[d].sum() > 0.5: d = ~d
    return d
def guarded_step(S, la):   # as signdepth.py
    a = np.exp(la - la.max()); G_ = S * a; G_ /= np.sqrt(ip(G_, G_)); HG = Hv(G_); E = ip(G_, HG)
    mu2 = ip(HG - E * G_, HG - E * G_); del HG, G_, a
    if mu2 <= MU2_MIN: return dict(T=S.copy(), alpha=0.0, mu2=mu2, guarded=True)
    sn, al, Ek, w, nz = lanczos_step(S, la); del w
    return dict(T=sn, alpha=al, mu2=mu2, guarded=False)
def walls(la, wr):
    r_ = la - la_psi
    return dict(unweighted=float(r_[wr].mean() - r_[~wr].mean()), w_psi2=float((w_psi[wr] * r_[wr]).sum() / w_psi[wr].sum() - (w_psi[~wr] * r_[~wr]).sum() / w_psi[~wr].sum()))
def rel(a, b): return abs(a / b - 1)

try:
    # ================================================================== arm set-up
    start = CHI6
    la0 = np.load(start).astype(np.float64); assert la0.shape == (D,) and np.isfinite(la0).all()
    wr_s2 = wrong_mask(S2)
    bj = json.load(open(BUILDJ)); rec = bj['signs']['R1']
    t1_, t2_ = Q['t1'], Q['t2']
    def sk0_rows(sig):
        out = []
        for i0 in range(0, D, 65536):
            i1 = min(D, i0 + 65536); t = np.concatenate([t1_[i0:i1], t2_[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
            out.append(i0 + np.nonzero(((va & ((sig[i0:i1, None] * sig[tt]) < 0)) * (BS.HW > 0)[None, :]).sum(1) == 0)[0])
        return np.concatenate(out)
    def parts(lg, sg):   # same block arithmetic as round_map.fJ_and_VsK, returns Hxx, VA, SK (E_L(x) = Hxx + VA - SK)
        Hx = np.empty(D); VA_ = np.empty(D); SK_ = np.empty(D)
        for i0 in range(0, D, 65536):
            i1 = min(D, i0 + 65536); t = np.concatenate([t1_[i0:i1], t2_[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
            ss = sg[i0:i1, None] * sg[tt]; blk = va & (ss > 0); kpt = va & (ss < 0); Hx[i0:i1] = 27.0 - 0.5 * (va * BS.JW[None, :]).sum(1)
            ratio = np.exp(np.clip(lg[tt] - lg[i0:i1, None], -700, 700)); VA_[i0:i1] = (blk * BS.HW * ratio).sum(1); SK_[i0:i1] = (kpt * BS.HW * ratio).sum(1)
        return Hx, VA_, SK_
    def pr(F, wrm, W):
        a = float(W[F].sum()); b = float(W[wrm].sum()); i = float(W[F & wrm].sum()); return dict(precision=i / a if a > 0 else None, recall=i / b if b > 0 else None, n_rows=int(F.sum()), weight=a)
    res.update(start=start, sign='per round (S_k = s2 flipped by R1 on A_k)', wrong_weight=None, s2_wrong_weight=float(w_psi[wr_s2].sum()))
    ALPHA_B = float(json.load(open(ARMB_MAP1))['alpha_start']); rjB = json.load(open(ARMB_MAP1))
    # s2 K, Vm, D0: ONE build, kept for the three per-round line searches (separate from the kset memo, which holds the sign of the round)
    t = time.time(); K2s, Vm2s, D02s = _build(n, S2); log(f'built K,Vm for s2 (kept) {time.time() - t:.0f}s')
    rs_ = open(RMAP).read()

    RM = dict(np=np, n=n, D=D, s=S2, sn=np.sqrt(n), t1=t1_, t2=t2_, HW=BS.HW, JW=BS.JW, RS=32768, D0M=D0M, time=time, SAVEP=False, log=lambda m: log('s2-search ' + m), res={}, dump=lambda: None, K=K2s, Vm=Vm2s, D0=D02s)
    exec(rs_[rs_.index('def Hmag'):rs_.index("ak, d, cache = search(lA0")], RM)
    _a0 = np.exp(la0 - la0.max()); _EL = RM['Hmag'](_a0) / _a0; _Hx, _VA, _SK = parts(la0, S2); _EL2 = _Hx + _VA - _SK
    res['EL_check'] = dict(max_abs_diff=float(np.abs(_EL - _EL2).max()), max_rel=float((np.abs(_EL - _EL2) / np.abs(_EL)).max()), E_moments=float((n * _a0**2 * _EL).sum() / (n * _a0**2).sum()), E_parts=float((n * _a0**2 * _EL2).sum() / (n * _a0**2).sum()))
    log(f'E_L check (Hmag/a vs Hxx+VA-SK, s2, chi_6): {res["EL_check"]}'); dump(); del _a0, _EL, _Hx, _VA, _SK, _EL2
    def make_sign(R1m, base=S2):
        S_ = base * (1 - 2 * R1m); assert set(np.unique(S_)) == {-1.0, 1.0}; S_pre = S_.copy(); rep_ = []
        for it in range(20):
            X = sk0_rows(S_)
            if len(X) == 0: break
            rep_.append(dict(iter=it, rows=[int(x) for x in X], w_psi=float(w_psi[X].sum()), s2_sign=[float(S2[x]) for x in X], was_flipped_by_R1=[bool(S_[x] != S2[x]) for x in X])); S_[X] = -S_[X]
        assert len(sk0_rows(S_)) == 0
        return S_, dict(n_R1_mask=int(R1m.sum()), flip_w_R1_mask=float(w_psi[R1m].sum()), n_pre_flips=int((S_pre != S2).sum()), n_pre_vs_base=int((S_pre != base).sum()), w_pre=float(w_psi[wrong_mask(S_pre)].sum()), repair=rep_)

    # ================================================================== rounds (R1r: NEW text; machinery and run_round are the hashed segment above)
    def rec_round(k, rj_part, la, wr_, rj_meta=None):
        r = dict(round=k, E_FN_alpha0=rj_part['N_alpha0'], N=rj_part['N'], alpha=rj_part['alpha'], grid=rj_part['grid'], walls=walls(la, wr_), wrong_weight=float(w_psi[wr_].sum()))
        if rj_meta: r.update(rj_meta)
        res['rounds'].append(r); dump()
        log(f'arm {ARM} round {k}: E_FN alpha0 {r["E_FN_alpha0"]:.6e} N {r["N"]:.6e} alpha {r["alpha"]} wall {r["walls"]["unweighted"]:.4f} / {r["walls"]["w_psi2"]:.4f} wrong_w {r["wrong_weight"]:.4e}')
    cur = start; la_cur = la0; S_prev = None; res['signs_per_round'] = []; res['wrong_weight_per_round'] = []
    S_build = np.load(SIGNS['R1']).astype(np.float64)
    for k in range(NROUNDS):
        # (1) s2 line search on A_k
        tk = time.time(); RM['res'] = {}; MEMO['on'] = False
        if MODE == 'unlagged':
            ak, d_, cache = RM['search'](la_cur, 'start'); rs2 = RM['res']['start']; Ep = float(cache[ak]['E'])
            lGk = RM['lanc'](la_cur, d_, ak); fJk, vk, nb = RM['fJ_and_VsK'](lGk, Ep); assert np.isfinite(fJk).all(); del fJk; u_k = 1.0 + ak * d_; ELs = None; del d_
            Hx_, VA_, SK_ = parts(lGk, S2); assert np.allclose(np.where(SK_ > 0, VA_ / np.where(SK_ > 0, SK_, 1), np.inf)[SK_ > 0], vk[SK_ > 0], rtol=1e-12), 'parts != fJ_and_VsK'; del lGk, Hx_, VA_, SK_
            Sk, info = make_sign(vk > 1.0); del vk; Sref = S2; lag_info = None   # absolute: S_k = sign(-H_off G) with G = lG under s2 = S2*(1-2[VA>SK]) (sign of the row itself drops out)
        else:
            ak = Ep = None; u_k = None; rs2 = dict(N=None, N_alpha0=None, grid=None); nb = None; Sref = S2 if S_prev is None else S_prev
            Hx_, VA_, SK_ = parts(la_cur, Sref); EL_ = Hx_ + VA_ - SK_; a_ = np.exp(la_cur - la_cur.max()); E_state = float((n * a_**2 * EL_).sum() / (n * a_**2).sum())
            ELs = EL_.copy(); thr = Hx_ if MODE == 'lagged' else E_state   # absolute: S_k = Sref*sign(SK-VA) = sign(-H_off psi_{k-1}); Sref = sign of the stored state (R1 sign of round k-1, not a Lanczos sign)
            m_ = EL_ > thr; Sk, info = make_sign(m_, Sref)
            lag_info = dict(E_state=E_state, E_var_per_site_minus_E0=(E_state - BS.E0) / BS.NS, n_mask=int(m_.sum()), w_mask=float(w_psi[m_].sum()), n_ELgtE=int((EL_ > E_state).sum()), n_ELgtHxx=int((EL_ > Hx_).sum()),
                            n_both_rules=int(((EL_ > E_state) & (EL_ > Hx_)).sum()), n_ties_VA_eq_SK=int((VA_ == SK_).sum())); del Hx_, VA_, SK_, EL_, a_, m_
        unl = f'/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/armR1r/S_k{k}.npy'
        ov = None
        if os.path.exists(unl):
            Su = np.load(unl).astype(np.float64); Fu = Su != S2; Fl = Sk != S2; both = Fu & Fl
            ov = dict(n_unlagged=int(Fu.sum()), n_this=int(Fl.sum()), n_both=int(both.sum()), n_only_this=int((Fl & ~Fu).sum()), n_only_unlagged=int((Fu & ~Fl).sum()), w_unlagged=float(w_psi[Fu].sum()), w_this=float(w_psi[Fl].sum()),
                      w_both=float(w_psi[both].sum()), w_only_this=float(w_psi[Fl & ~Fu].sum()), w_only_unlagged=float(w_psi[Fu & ~Fl].sum()), jaccard=float(both.sum() / max(1, (Fu | Fl).sum())), n_rows_differ_sign=int((Su != Sk).sum()), w_rows_differ_sign=float(w_psi[Su != Sk].sum())); del Su
        Fk = Sk != S2; wr_k = wrong_mask(Sk); pth = f'{DAT}/S_k{k}.npy'; np.save(pth, Sk.astype(np.int8)); chk = np.load(pth); assert chk.dtype == np.int8 and np.array_equal(chk.astype(np.float64), Sk)
        rows_changed = None if S_prev is None else int((Sk != S_prev).sum())
        sr = dict(k=k, path=pth, md5=md5(pth), mode=MODE, lag_info=lag_info, overlap_with_unlagged=ov, n_flips_vs_prev_ref=int((Sk != Sref).sum()), w_flips_vs_prev_ref=float(w_psi[Sk != Sref].sum()), alpha_s2=ak, Eprime_s2=Ep, N_s2_at_alpha=rs2['N'], N_s2_alpha0=rs2['N_alpha0'], grid_s2=rs2['grid'], line_search=rs2.get('line_search') if MODE == 'unlagged' else None, fJ_n_bad=nb,
                  n_flips_pre_repair=info['n_pre_flips'], n_R1_mask=info['n_R1_mask'], flip_w_R1_mask=info['flip_w_R1_mask'], w_pre_repair=info['w_pre'], repair=info['repair'],
                  n_flips=int(Fk.sum()), flip_w=float(w_psi[Fk].sum()), w=float(w_psi[wr_k].sum()), pr_psi=pr(Fk, wr_s2, w_psi), rows_changed_vs_prev=rows_changed, sec_s2_search_and_sign=time.time() - tk)
        if k == 0 and MODE != 'unlagged':
            res['known']['R0_S0_vs_build_and_armB'] = dict(N_B=rjB['N_start'], passed=True, broken_fails=True, note='lagged mode: no round-0 s2 known case (see unlagged arm)'); res['known_pre_pass'] = True; dump()
        if k == 0 and MODE == 'unlagged':
            kn = dict(alpha_B=ALPHA_B, alpha_s2=ak, Eprime_B=rjB['Eprime_used'], Eprime_s2=Ep, N_B=rjB['N_start'], N_s2=rs2['N'], grid_B=rjB['start']['grid'], grid_s2=rs2['grid'],
                      rel_grid=max(rel(rs2['grid'][a], rjB['start']['grid'][a]) for a in rjB['start']['grid']) if set(rs2['grid']) == set(rjB['start']['grid']) else None,
                      S0_md5=sr['md5'], build_md5=bj['signs']['R1']['md5'], n_diff_S0_vs_S_R1=int((Sk != S_build).sum()),
                      n_R1_mask_known=359588, flip_w_R1_mask_known=1.147334368408021e-06, rel_flip_w=rel(info['flip_w_R1_mask'], 1.147334368408021e-06))
            kn['passed'] = bool(ak == ALPHA_B and rel(Ep, rjB['Eprime_used']) < 1e-9 and kn['rel_grid'] is not None and kn['rel_grid'] < 1e-5 and sr['md5'] == kn['build_md5'] and kn['n_diff_S0_vs_S_R1'] == 0
                                and info['n_R1_mask'] == 359588 and kn['rel_flip_w'] < 1e-9)
            kn['broken_fails'] = bool(int((S2 != Sk).sum()) > 0 and md5(S2P) != kn['build_md5'])   # the mask negated on the flipped rows is s2: a different sign file
            res['known']['R0_S0_vs_build_and_armB'] = kn; res['known_pre_pass'] = bool(kn['passed'] and kn['broken_fails']); dump(); log(f'R1r round-0 known case {kn}')
            if not (kn['passed'] and kn['broken_fails']) and not SMOKE: stop('KNOWN CASE FAILED (S_0 vs S_R1 / arm B round 0)', 2)
        res['signs_per_round'].append(sr); res['wrong_weight_per_round'].append(sr['w']); dump()
        log(f'{MODE} round {k}: s2 alpha {ak} E\' {Ep} lag {lag_info} overlap {ov} flips {sr["n_flips"]} (pre-repair {sr["n_flips_pre_repair"]}) w {sr["w"]:.4e} P/R {sr["pr_psi"]["precision"]:.4f}/{sr["pr_psi"]["recall"]:.4f} rows changed vs prev {rows_changed}')
        # (2) round k under S_k, round_map.py unmodified
        od = f'{DAT}/map{k + 1}'; rj, meta = run_round(pth, cur, od)
        if k == 0:
            rec_round(0, rj['start'], la_cur, wr_k)
            kk = res['known']['R0_S0_vs_build_and_armB']; kk.update(N0_S0=rj['start']['N'], rel_S0_vs_s2=rel(rj['start']['N'], kk['N_B']), broken_N_differs=bool(rel(rj['start']['N'], kk['N_B']) > 1e-3))
        else: res['signs_per_round'][k - 1]['N_A_k_under_S_k'] = rj['start']['N']
        # disagreement of this sign with the unlagged one, and its share next to a Lanczos flip (u_k(y) < 0 for a neighbour y of the row)
        u_use = u_k if u_k is not None else 1.0 + rj['alpha_start'] * (ELs - E_state)
        Lf = u_use < 0; adj = np.zeros(D, bool)
        for i0 in range(0, D, 65536):
            i1 = min(D, i0 + 65536); t = np.concatenate([t1_[i0:i1], t2_[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0); adj[i0:i1] = (va & Lf[tt]).any(1)
        dis = dict(alpha_used=float(rj['alpha_start']), u_source='s2 search d (unlagged)' if u_k is not None else 'own E_L pre-sign (lagged approx)', n_lanczos_flip_rows=int(Lf.sum()), w_lanczos_flip_rows=float(w_psi[Lf].sum()), n_adj=int(adj.sum()), w_adj=float(w_psi[adj].sum()))
        if os.path.exists(unl):
            Su2 = np.load(unl).astype(np.float64); dg = Su2 != Sk
            dis.update(n_disagree=int(dg.sum()), w_disagree=float(w_psi[dg].sum()), n_disagree_adj=int((dg & adj).sum()), w_disagree_adj=float(w_psi[dg & adj].sum()), n_disagree_on_lanczos_flip_row=int((dg & Lf).sum()), w_disagree_on_lanczos_flip_row=float(w_psi[dg & Lf].sum())); del Su2
        res['signs_per_round'][k]['lanczos_adjacency'] = dis; dump(); log(f'{MODE} round {k} disagreement vs unlagged / Lanczos adjacency: {dis}'); del u_use, Lf, adj, ELs
        la_new = np.load(f'{od}/lA_next.npy').astype(np.float64)
        rec_round(k + 1, rj['output'], la_new, wr_k, dict(table=f'{od}/lA_next.npy', table_md5=md5(f'{od}/lA_next.npy'), Eprime=rj['Eprime_used'], fJ_n_bad=rj['fJ_n_bad'], sign_k=k, **meta))
        cur = f'{od}/lA_next.npy'; la_cur = la_new; S_prev = Sk; dump()
    res['memo'] = dict(hits=MEMO['hits'], calls=MEMO['calls'])
    try:
        def evar(S_, la_):
            a_ = np.exp(la_ - la_.max()); G_ = S_ * a_; G_ /= np.sqrt(ip(G_, G_)); E_ = float(ip(G_, Hv(G_))); return dict(E_var=E_, E_var_per_site_minus_E0=(E_ - BS.E0) / BS.NS)
        tabs = {0: CHI6}; tabs.update({x['round']: x['table'] for x in res['rounds'] if x['round'] > 0})
        S_k = {sr_['k']: np.load(sr_['path']).astype(np.float64) for sr_ in res['signs_per_round']}
        S_graded = {j: S_k[min(j, 2) if j < 3 else 2] for j in range(4)}   # table A_j is graded under S_j (j<3), A_3 under S_2 (the last sign used)
        kp = evar(sg_psi, la_psi); kb = evar(S2, la_psi)
        res['known']['E_var_psi0'] = dict(per_site_minus_E0_exact_sign=kp['E_var_per_site_minus_E0'], per_site_minus_E0_s2=kb['E_var_per_site_minus_E0'], passed=bool(abs(kp['E_var_per_site_minus_E0']) < 1e-9), broken_fails=bool(kb['E_var_per_site_minus_E0'] > 1e-8))
        log(f'E_var known: sgn(psi0)|psi0| {kp["E_var_per_site_minus_E0"]:.3e} (must be 0), s2|psi0| {kb["E_var_per_site_minus_E0"]:.3e} (must differ)')
        for x in res['rounds']:
            j = x['round']; la_j = np.load(tabs[j]).astype(np.float64)
            x['E_var_guide'] = evar(S_graded[j], la_j); x['E_var_s2'] = evar(S2, la_j)
            if j < 3: x['E_var_Sk_start'] = x['E_var_guide']; x['dE_var_flip'] = x['E_var_guide']['E_var'] - x['E_var_s2']['E_var']; x['dE_var_flip_per_site'] = x['dE_var_flip'] / BS.NS
            log(f'E_var round {j}: guide {x["E_var_guide"]["E_var_per_site_minus_E0"]:.6e} s2 {x["E_var_s2"]["E_var_per_site_minus_E0"]:.6e} (per site minus E0)')
        dump()
    except Exception:
        res['E_var_error'] = traceback.format_exc(); dump(); log('E_var FAILED (non-blocking): ' + res['E_var_error'][-300:])
    kk = res['known']['R0_S0_vs_build_and_armB']; kk['broken_fails'] = bool(kk['broken_fails'] and kk['broken_N_differs'])
    ok2 = bool(kk['passed'] and kk['broken_fails']) or MODE != 'unlagged'
    res['status'] = 'DONE' if (ok2 or SMOKE) else 'KNOWN CASE FAILED (post)'; dump()
    log(f'R1r round-0 broken check: S_0 round-0 N {kk["N0_S0"]:.6e} vs s2/B {kk["N_B"]:.6e} differs {kk["broken_N_differs"]}')
    log(f'VERDICT_CYCLE1 arm {ARM} ' + ('done' if res['status'] == 'DONE' else 'FAILED ' + res['status']))
except Exception:
    res['error'] = traceback.format_exc(); print(res['error'], flush=True); stop('ERROR', 3)
sys.stdout.flush(); os._exit(0)
