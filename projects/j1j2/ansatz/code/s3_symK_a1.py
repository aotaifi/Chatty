"""s3_symK_a1.py OUT.json --params K_NPZ [--X0 X0.npy ...] [--nrand 64] (symK_8x8 known case, 2026-12-10)
A1-weight check of the projection override that s3_grade --proj feeds to the FN guide (pp2_lemma.PP2.from_rbmpp_npz(params, proj=...)):
  for proj in translations | full | full_permbroken, on configurations x (walker starts X0 + random S^z = 0 configurations):
    inv_T  = max |lnB(t x) - lnB(x)| over random translations t (x spin flip),       imag part taken mod 2 pi
    inv_PG = max |lnB(g x) - lnB(x)| over random space-group elements g (x spin flip)
  K (translations): inv_T ~ 1e-12, inv_PG O(1) (K carries no point-group projection);  PK (full): both ~ 1e-12;  BROKEN full_permbroken: inv_PG O(1).
  match_rb = max over x of |[lnB_pp2(x) - lnB_pp2(x_0)] - [lnpsi_rb(x) - lnpsi_rb(x_0)]| between pp2_lemma 'full' and rbmpp_lib 'full' (the object of the variational
  check ppsum_8x8_fitK/check2.json 'PK'), imag mod 2 pi: ~1e-10 means the FN guide's PK is the variational PK.
Verdict line: 'A1CHECK PASS' iff full inv_PG < 1e-8, translations inv_T < 1e-8 and inv_PG > 1e-3, permbroken inv_PG > 1e-3, match_rb < 1e-8."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import pp2_lemma as PL
import rbmpp_lib as RB


def dl(a, b):
    d = np.asarray(a) - np.asarray(b); im = (d.imag + np.pi) % (2 * np.pi) - np.pi
    return np.abs(d.real + 1j * im)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params', required=True); ap.add_argument('--X0', nargs='*', default=[])
    ap.add_argument('--nrand', type=int, default=64); ap.add_argument('--nX0', type=int, default=32); ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    xs = [np.load(f).astype(np.int8)[:a.nX0] for f in a.X0]
    N = 64; R = np.ones((a.nrand, N), np.int8)
    for i in range(a.nrand): R[i, rng.permutation(N)[:N // 2]] = -1
    X = np.concatenate(xs + [R]).astype(np.float64); assert np.all(X.sum(1) == 0)
    G = PL.Lat(8, 'full').IMG[:512]                                  # space group (512) in pp2_lemma / rbmpp_lib order, translation-major
    out = dict(params=os.path.abspath(a.params), n_configs=int(len(X)))
    for proj in ('translations', 'full', 'full_permbroken'):
        p = PL.PP2.from_rbmpp_npz(a.params, proj=proj); l0 = np.asarray(PL.logB(p, X))
        gT = rng.integers(0, 64, len(X)) * 8; gP = rng.integers(0, 512, len(X)); fT = rng.choice([1.0, -1.0], len(X)); fP = rng.choice([1.0, -1.0], len(X))
        XT = fT[:, None] * X[np.arange(len(X))[:, None], G[gT]]; XP = fP[:, None] * X[np.arange(len(X))[:, None], G[gP]]
        out[proj] = dict(n_images=int(p.lat.nI), inv_T=float(np.max(dl(PL.logB(p, XT), l0))), inv_PG=float(np.max(dl(PL.logB(p, XP), l0))),
                         inv_PG_median=float(np.median(dl(PL.logB(p, XP), l0))))
        print(proj, out[proj], flush=True)
        if proj == 'full': lfull = l0
    z = np.load(a.params); pr = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
    lat = RB.Lattice(8, 0.5, 'full'); lp = jax.jit(jax.vmap(lambda s: RB.make_fns(lat)['logpsi'](pr, s)))
    lrb = np.concatenate([np.asarray(lp(jnp.asarray(X[i:i + 16]))) for i in range(0, len(X), 16)])
    out['match_rb'] = float(np.max(dl(lfull - lfull[0], lrb - lrb[0]))); out['rb_n_images'] = int(lat.nI)
    ok = (out['full']['inv_PG'] < 1e-8 and out['full']['inv_T'] < 1e-8 and out['translations']['inv_T'] < 1e-8 and out['translations']['inv_PG'] > 1e-3
          and out['full_permbroken']['inv_PG'] > 1e-3 and out['match_rb'] < 1e-8)
    out['verdict'] = 'A1CHECK PASS' if ok else 'A1CHECK FAIL'
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f"{out['verdict']}: full inv_T {out['full']['inv_T']:.2e} inv_PG {out['full']['inv_PG']:.2e}; translations inv_T {out['translations']['inv_T']:.2e} inv_PG {out['translations']['inv_PG']:.2e}; "
          f"permbroken inv_PG {out['full_permbroken']['inv_PG']:.2e}; pp2 full vs rbmpp_lib full {out['match_rb']:.2e} ({out['rb_n_images']} images)", flush=True)


if __name__ == '__main__':
    main()
