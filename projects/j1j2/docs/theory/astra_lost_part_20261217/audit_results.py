#!/usr/bin/env python3
"""Re-derive table claims from stored arrays; write aggregate tables and manifest.

Known case: exact energy/state reconstruction. Broken case: a deliberately
corrupted energy record must be rejected. No optimization or new samples.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
from pathlib import Path
from lost_part_check import np, linalg, sparse, Lattice, Container, table, dump, HERE, DEFAULT


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_energy(recorded, actual):
    if abs(recorded-actual) > 2e-10:
        raise ValueError('Energy record does not match stored wavefunction')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--manifest-only', action='store_true')
    args = parser.parse_args()
    if not args.manifest_only:
        summary, allrounds, checks, locality, spectrum, nodes = [], [], [], [], [], []
        for geo in ('3x4', '4x4'):
            s = Lattice(*map(int, geo.split('x')))
            for path in sorted(args.output.glob(f'{geo}_s*_anatomy.tsv')):
                record = rows(path)[0]
                if record['status'] != 'nonzero_residual':
                    continue
                prefix = path.name.removesuffix('_anatomy.tsv')
                a = np.load(args.scratch/f'{prefix}_anatomy.npz')
                y, r = a['y'], a['residual']
                u, sing, _ = linalg.svd(np.column_stack([y, a['tangent']]), full_matrices=False)
                old = u[:, sing > sing[0]*1e-9]
                w = a['seeds']-old @ (old.T @ a['seeds'])
                k = w.T @ w
                c = -.5*s.couplings
                reconstructed = w @ c
                assert linalg.norm(reconstructed-r) < 2e-10
                ev, evec = linalg.eigh(k)
                keep = ev > max(ev)*1e-10
                weights = ev[keep]*(evec[:, keep].T @ c)**2
                order = np.argsort(weights)[::-1]
                weights = weights[order]
                for rank, weight in enumerate(weights):
                    spectrum.append(dict(case=prefix, mode_rank=rank+1,
                        residual_fraction=float(weight/(r @ r)),
                        cumulative=float(weights[:rank+1].sum()/(r @ r))))
                record.update(gram_participation=float(np.trace(k)**2/np.sum(k*k)),
                    modes_for_half=int(np.searchsorted(np.cumsum(weights), .5*(r @ r))+1),
                    sum_variance_over_diagonal=float((c @ k @ c)/np.sum(c*c*np.diag(k))),
                    k50_fraction=float(record['k50'])/s.nb)
                for distance in sorted(set(int(min(s.dist[i, k0], s.dist[i, ll], s.dist[j, k0], s.dist[j, ll]))
                        for i, j, _ in s.bonds for k0, ll, _ in s.bonds)):
                    correlations = []
                    for b, (i, j, _) in enumerate(s.bonds):
                        for d in range(b):
                            k0, ll, _ = s.bonds[d]
                            dd = min(s.dist[i, k0], s.dist[i, ll], s.dist[j, k0], s.dist[j, ll])
                            if dd == distance and k[b, b]*k[d, d] > 1e-30:
                                correlations.append(k[b, d]/np.sqrt(k[b, b]*k[d, d]))
                    if correlations:
                        locality.append(dict(case=prefix, min_endpoint_distance_squared=distance,
                            pairs=len(correlations), mean_correlation=float(np.mean(correlations)),
                            mean_absolute_correlation=float(np.mean(abs(np.array(correlations))))))
                order = np.argsort(y*y)
                prob, weight = y[order]**2, r[order]**2
                before = np.r_[0., np.cumsum(prob)[:-1]]
                for decile in range(10):
                    amount = np.maximum(0, np.minimum(before+prob, (decile+1)/10)-np.maximum(before, decile/10))
                    fraction = np.divide(amount, prob, out=np.zeros_like(amount), where=prob > 0)
                    nodes.append(dict(case=prefix, born_decile=decile+1,
                                      lost_weight_fraction=float(fraction @ weight/(r @ r)),
                                      configuration_fraction=float(fraction.sum()/s.dim)))
                summary.append(record)
                for kind in ('pp', 'lanczos_pp', 'exchange_backflow'):
                    rr = rows(args.output/f'{prefix}_{kind}_rounds.tsv')
                    allrounds.extend(rr)
                    stored = np.load(args.scratch/f'{prefix}_{kind}_rounds.npz')
                    model = Container(s, kind, float(stored['anchor']))
                    max_state, max_energy = 0., 0.
                    for stage, row in enumerate(rr):
                        actual = model.evaluate(stored['theta'][stage])
                        max_state = max(max_state, linalg.norm(actual-stored['y'][stage]))
                        energy = float(actual @ (s.H @ actual))/s.n
                        require_energy(float(row['evar_per_site']), energy)
                        max_energy = max(max_energy, abs(float(row['evar_per_site'])-energy))
                    yy, phi = stored['y'][-1], stored['final_fn_phi']
                    coo = s.off.tocoo()
                    bad = coo.data*yy[coo.row]*yy[coo.col] > 0
                    cmat = sparse.csr_matrix((coo.data[bad], (coo.row[bad], coo.col[bad])), shape=s.H.shape)
                    hfn = s.H-cmat+sparse.diags((cmat @ yy)/yy)
                    fnres = linalg.norm(hfn @ phi-float(rr[-1]['efn_per_site'])*s.n*phi)
                    assert max_state < 1e-11 and fnres < 2e-7
                    broken_rejected = False
                    try:
                        require_energy(float(rr[-1]['evar_per_site'])+.001, energy)
                    except ValueError:
                        broken_rejected = True
                    assert broken_rejected
                    checks.append(dict(case=prefix, container=kind, rounds=len(rr)-1,
                        max_state_reconstruction_error=float(max_state), max_energy_error=float(max_energy),
                        final_fn_eigen_residual=float(fnres), broken_energy_rejected=broken_rejected))
        assert len(checks) >= 6, 'Both comparison sizes must have completed all three containers'
        table(args.output/'anatomy_summary.tsv', summary)
        table(args.output/'rounds_summary.tsv', allrounds)
        table(args.output/'locality.tsv', locality)
        table(args.output/'residual_spectrum.tsv', spectrum)
        table(args.output/'node_deciles.tsv', nodes)
        dump(args.output/'audit.json', dict(verdict='PASS: all saved states and energies re-derived; corrupted records rejected', checks=checks))
        print('PASS: artifact audit', flush=True)
    input_paths = [HERE/'PROTOCOL.md', HERE.parent/'2026-11-26_resting_energy.md',
        HERE.parent/'astra_growth_rule_20261215/ANSWER.md', HERE.parents[2]/'FOUNDATIONS.md',
        HERE.parents[2]/'TRIED_IDEAS.md', HERE.parents[2]/'PLAN_pfaffian.md',
        HERE.parents[2]/'ansatz/code/cx_c1fit.py',
        HERE.parent/'astra_loop_principle_20261214/exact_check.py']
    inputs = [dict(path=str(path), sha256=digest(path)) for path in input_paths if path.exists()]
    files = [dict(path=str(path.relative_to(HERE)), bytes=path.stat().st_size, sha256=digest(path))
             for path in sorted(HERE.iterdir()) if path.is_file() and path.name != 'manifest.json']
    scratch = [dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))
               for path in sorted(args.scratch.iterdir()) if path.is_file()]
    dump(HERE/'manifest.json', dict(date='2026-12-17', inputs=inputs, artifacts=files,
        scratch=scratch, resources='CPU only, one BLAS thread; no cluster jobs',
        scope='No deletions or intentional writes outside the protocol directory and specified scratch',
        note='Manifest excludes its own hash. Initial rounds.log records the rejected 2x6 zero-residual case.'))


if __name__ == '__main__':
    main()
