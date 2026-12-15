#!/usr/bin/env python3
"""Regenerate the saturation review's tables, marked Markdown, and manifest."""
import csv
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
SCRATCH=Path('/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_saturation')
NAMES=dict(correlator='Correlator',pair_product='Pair product',jastrow='Long-range Jastrow',
           plaquette='Plaquette',rbm='One RBM unit',second_pp='Second PP',backflow='Backflow',lanczos='Lanczos')


def load(name):return json.loads((HERE/(name+'.json')).read_text())
def fmt(x,n=7):return '—' if x is None else f'{x:.{n}f}'
def sci(x):return f'{x:.2e}'
def md(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def tsv(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,delimiter='\t');w.writeheader();w.writerows(rows)


def main():
    p,l,g,f,v,d=map(load,['prepare','loops','growth','factor','verification','diagnostics'])
    assert v['PASS'] and d['broken_retention_detected']
    assert all(x['bound'] for x in d['endpoints'])
    blocks={};endpoint=[];rows=[]
    for model in ['correlator','pair_product']:
        for fit in ['exact','truncated']:
            a=l['endpoints'][model+'_'+fit]
            endpoint.append(dict(model=model,fit=fit,**a))
            rows.append([NAMES[model],fit,a['rounds'],fmt(a['evar']/16,9),fmt(a['efn']/16,9),sci(abs(a['ritz_error'])),a['sign_flips']])
    tsv('q1_endpoints.tsv',endpoint)
    blocks['q1_endpoints']=md(['Form','Fit','Rounds','Evar/N','EFN/N','Absolute Ritz error (total)','Sign changes accumulated'],rows)
    tsv('q1_rounds.tsv',l['rows']);rows=[]
    for model in ['correlator','pair_product']:
        for fit in ['exact','truncated']:
            rr=[x for x in l['rows'] if x['model']==model and x['fit']==fit]
            for x in [rr[0],rr[2],rr[-1]]:
                rows.append([NAMES[model],fit,x['round']+1,fmt(x['D'],5),fmt(x['I_over_D'],5),fmt(x['tangent_fraction'],5),fmt(x['share'],5)])
    blocks['q1_rounds']=md(['Form','Fit','Round','D','I/D','f','Kept share K'],rows)
    tsv('q1_local.tsv',l['local']);rows=[]
    for x in l['local']:
        if x['tau']!=1e-4:continue
        rows.append([NAMES[x['model']],x['eta'],fmt(x['predicted_share']),fmt(x['share']),fmt(x['predicted_one_minus_I_D']),fmt(x['one_minus_I_D'])])
    blocks['q1_local']=md(['Form','eta','Predicted K','Measured K','Predicted 1-I/D','Measured 1-I/D'],rows)

    base=g['base'];grow=[];rows=[];fnrows=[];fnmd=[]
    eq={(x['candidate'],x['objective']):x for x in d['endpoints']}
    for name,c in g['candidates'].items():
        a,b=c['var_opt'],c['fn_opt'];sc=c['score']
        svar,sfn=sc['var_score'],sc['fn_score']
        av,af=(base['evar']-a['evar'])/16,(base['efn']-a['efn'])/16
        cone=c['details'].get('quadratic_cone',{})
        grow.append(dict(candidate=name,var_score=svar,fn_score=sfn,
                         var_cone_score=cone.get('var',{}).get('score'),fn_cone_score=cone.get('fn',{}).get('score'),
                         evar=a['evar']/16,efn=a['efn']/16,gain_var=av,gain_fn=af,
                         projected_gradient=eq[name,'var']['projected_gradient'],at_bound=a['at_bound']))
        vs=fmt(svar,4);fs=fmt(sfn,4)
        if cone:vs+='; cone '+fmt(cone['var']['score'],4);fs+='; cone '+fmt(cone['fn']['score'],4)
        quality='bound' if a['at_bound'] else 'interior'
        rows.append([NAMES[name],vs,fs,fmt(av),fmt(af),quality])
        diag=eq[name,'fn'];status=[]
        if diag['boundary']:status.append('bound')
        if diag['at_guide_node']:status.append('node')
        if diag['projected_gradient']>1e-6:status.append('not stationary')
        if not status:status=['interior stationary']
        fnrows.append(dict(candidate=name,evar=b['evar']/16,efn=b['efn']/16,gain_var=(base['evar']-b['evar'])/16,
                           gain_fn=(base['efn']-b['efn'])/16,projected_gradient=diag['projected_gradient'],
                           min_abs=diag['min_abs'],status=', '.join(status)))
        fnmd.append([NAMES[name],fmt(fnrows[-1]['gain_var']),fmt(fnrows[-1]['gain_fn']),sci(diag['projected_gradient']),sci(diag['min_abs']),', '.join(status)])
    tsv('q2_growth.tsv',grow);tsv('q2_fn.tsv',fnrows);tsv('q2_endpoint_checks.tsv',d['endpoints'])
    tsv('criterion_directions.tsv',d['directions'])
    blocks['q2_growth']=md(['Added piece','A_V (total-energy squared)','A_F (total-energy squared)','Gain Evar/N at Evar fit','Gain EFN/N at Evar fit','Evar endpoint'],rows)
    blocks['q2_fn']=md(['Added piece','Gain Evar/N at FN fit','Gain EFN/N at FN fit','Projected gradient','Min orbit amplitude','FN search status'],fnmd)
    def order(key):return ' > '.join(NAMES[x['candidate']] for x in sorted(grow,key=key,reverse=True))
    vo=order(lambda x:x['var_score']);vc=order(lambda x:x['var_cone_score'] if x['var_cone_score'] is not None else x['var_score'])
    ao=order(lambda x:x['gain_var']);fo=order(lambda x:x['fn_score']);fa=order(lambda x:x['gain_fn'])
    fn_order=' > '.join(NAMES[x['candidate']] for x in sorted(fnrows,key=lambda x:x['gain_fn'],reverse=True))
    blocks['q2_order']='\n\n'.join([
        '**Ordinary variational-score order:** '+vo+'.',
        '**With the RBM cone score:** '+vc+'.',
        '**Measured variational-gain order:** '+ao+'. **Neither score orders every finite gain correctly.**',
        '**Ordinary FN-score order:** '+fo+'.',
        '**Measured FN-gain order after variational reoptimization:** '+fa+'.',
        '**Achieved FN-gain order after FN-directed reoptimization:** '+fn_order+'. This last order concerns achieved energies, with the convergence qualifications in the next table.'])

    fr=[];rows=[];selected=[];dr=[];dm=[]
    for name,c in f.items():
        for x in c['rounds']:
            r=dict(model=name,**x,delta_var=(x['evar']-c['base']['evar'])/16,
                   delta_fn=(x['efn']-c['base']['efn'])/16,fn_slope_per_site=x['fn_slope']/16,full_fn_slope_per_site=x['full_fn_slope']/16)
            fr.append(r)
            if x['c'] in [0,.05,.2,.8,1.,2.]:
                rows.append([NAMES[name],x['c'],fmt(r['full_fn_slope_per_site']),fmt(r['fn_slope_per_site']),fmt(r['delta_fn']),x['sign_flips']])
        x=c['optimized_c'];selected.append([NAMES[name],fmt(x['c'],6),fmt(x['target_e']/16),fmt((x['evar']-c['base']['evar'])/16),fmt((x['efn']-c['base']['efn'])/16)])
        for key,label in [('base','c=0 endpoint'),('direct','Direct HF descent'),('copy','HF-target + overlap fit')]:
            x=c[key]
            dr.append(dict(model=name,method=key,evar=x['evar']/16,efn=x['efn']/16,
                           gain_fn=(c['base']['efn']-x['efn'])/16,force=x.get('force'),iterations=x.get('iterations')))
            dm.append([NAMES[name],label,fmt(x['evar']/16,9),fmt(x['efn']/16,9),fmt(dr[-1]['gain_fn'],9),sci(x['force']) if 'force' in x else '—'])
    tsv('q3_factors.tsv',fr);tsv('q3_descent.tsv',dr)
    blocks['q3_factors']=md(['Form','c','Full-space FN slope/N','Projected FN slope/N','Finite Delta EFN/N','Sign changes'],rows)
    blocks['q3_selected']=md(['Form','Selected c in [0,2]','Target Evar/N','Stored Delta Evar/N','Stored Delta EFN/N'],selected)
    blocks['q3_descent']=md(['Form','Method','Evar/N','EFN/N','FN gain/N','FN force norm'],dm)
    err=max(abs(x['actual']-x['predicted']) for x in d['directions'] if x['eps']==1e-6)
    verr=max(x['fn_residual'] for x in d['endpoints'])
    blocks['verification']=md(['Check','Result'],[
        ['Verification gate','PASS'],['Independent full-space ground-energy discrepancy',sci(abs(p['E0']-p['full_E0']))],
        ['Full-space ground residual',sci(p['full_residual'])],['Affine pair-product identity error',sci(p['pair_affine_error'])],
        ['Worst candidate Jacobian finite-difference error',sci(max(v[k]['jacobian_error'] for k in g['candidates']))],
        ['Worst exact FN gradient vs five-point derivative',sci(v['worst_gradient_error'])],
        ['Worst full-space FN operator reconstruction error',sci(max(v[k]['operator_error'] for k in ['pp_full','flipped_full']))],
        ['Worst full-space FN eigen residual',sci(max(v[k]['residual'] for k in ['pp_full','flipped_full']))],
        ['Worst growth-endpoint FN eigen residual',sci(verr)],
        ['Finite-step energy identity error',sci(d['finite_energy_identity_error'])],
        ['Exact-fit identity 1-I/D=f error',sci(d['exact_I_D_identity_error'])],
        ['Local score directional slope error at epsilon=1e-6',sci(err)+' (finite-step truncation)'],
        ['All reported growth endpoints obey E0 <= EFN <= Evar','PASS'],
        ['Broken frozen sign graph: energy error',fmt(v['broken_frozen_graph_error'],5)],
        ['Broken guide-density force vs correct force',sci(v['broken_guide_density_force'])+' vs '+fmt(v['correct_fn_force'],6)],
        ['Broken K=1-I/D control: discrepancy',fmt(d['broken_retention_identity_error'],6)]])
    answer=(HERE/'ANSWER.md').read_text()
    for name,block in blocks.items():
        pattern=r'<!-- BEGIN '+name+r' -->.*?<!-- END '+name+r' -->'
        replacement='<!-- BEGIN '+name+' -->\n'+block+'\n<!-- END '+name+' -->'
        answer,count=re.subn(pattern,lambda _:replacement,answer,flags=re.S)
        assert count==1,(name,count)
    (HERE/'ANSWER.md').write_text(answer)
    sources=[HERE/'PROTOCOL.md',HERE/'THEORY_BEFORE_RUN.md',HERE/'saturation_check.py',HERE/'write_tables.py',
             HERE.parent/'astra_loop_principle_20261214/exact_check.py']
    results=[HERE/(n+'.json') for n in ['prepare','loops','growth','factor','verification','diagnostics']]
    tables=sorted(HERE.glob('*.tsv'))
    files=sources+results+tables+[HERE/'ANSWER.md',SCRATCH/'system.npz']
    manifest=dict(scratch=str(SCRATCH),cpu_only=True,cluster_jobs=[],N=16,J1=1,J2=.5,
                  numpy=p['numpy'],scipy=p['scipy'],
                  commands=['python3 saturation_check.py --phase all --scratch '+str(SCRATCH),'python3 write_tables.py'],
                  files=[dict(path=str(x),bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in files])
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PASS: tables generated; answer sections filled; source, result, and array hashes recorded.')


if __name__=='__main__':main()
