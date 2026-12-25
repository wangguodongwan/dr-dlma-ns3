"""Audit disjoint archived, strict, ablation and gated runs; compare on matched seeds."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch

from experiment import (BASE, ROOT, WEAK, CASES, N, W, LAG, SEEDS, POINTS,
                        complete, version, target, ARCHIVE)
from model import QNet,preset

OUT=BASE/'results'
GROUPS=('archive','strict','nimble','adam','onehot','period')
LABELS=['Before','Strict','Nimble','Adam','One-hot','Period']
WEAK_POINTS=list(dict.fromkeys(case[:3] for case in WEAK))


from tables import write_rows


def save(name,rows):
    write_rows(OUT/name,rows,8)


def compare(audit):
    OUT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'reference/paper.csv').open() as f:
        papers={(r['panel'],int(r['x']),round(float(r['q'])*10)):float(r['paper_total'])
                for r in csv.DictReader(f)}
    runs=[]
    entries={}
    errors=[]
    versions={}
    for name in GROUPS:
        cfg=None if name=='archive' else preset(name)
        if name=='period':
            cfg=replace(cfg,capacity=12000)
        versions[name]=ARCHIVE if cfg is None else version(cfg)
        network=QNet(cfg.dim if cfg else 60)
        cases=CASES if name in ('archive','onehot','period') else WEAK
        for case in cases:
            row,_=audit(case,network,cfg)
            period=row.get('phase_advantage')
            events=row.get('events',[])
            r=dict(variant=name,mode=cfg.mode if cfg else 'historical',version=versions[name],
                   period=len(period) if period else 0,events=len(events) if cfg else '')
            for k in ['panel','x','q','seed','total','theory','agent','tdma','aloha','collisions',
                      'idle','last_10000','updates','seconds','loss','same_trace_optimal_policy',
                      'extra_tx_tdma','wrong_free_actions','policy_regret']:
                r[k]=row[k]
            r['verified_decisions']=row.get('verified_decisions',0)
            runs.append(r)
            entries[name,case]=r
        print(f'{name}: {len(cases)} validated, version {versions[name]}',flush=True)
    save('runs.csv',runs)
    pilot=[]
    cfg=preset('period')
    network=QNet(cfg.dim)
    for case in WEAK:
        if complete(case,cfg):
            row,_=audit(case,network,cfg)
            pilot.append({k:row[k] for k in ('panel','x','q','seed','total','updates')})
    if pilot:
        save('period_4000_pilot.csv',pilot)
    means=[]
    by_key={}
    for name in GROUPS:
        for point in POINTS:
            if (name,point+(42,)) not in entries:
                continue
            group=[entries[name,point+(s,)] for s in SEEDS]
            p,x,q=point
            values=np.array([r['total'] for r in group])
            updates=np.array([r['updates'] for r in group])
            mean=values.mean()
            theory=group[0]['theory']
            r=dict(variant=name,panel=p,x=x,q=q/10,mean=mean,sd=values.std(ddof=1),
                   updates=updates.mean(),updates_sd=updates.std(ddof=1),theory=theory,
                   diff_theory=mean-theory,paper_total=papers[point],diff_paper=mean-papers[point],
                   last_10000=np.mean([v['last_10000'] for v in group]),
                   minimum=min(values),maximum=max(values))
            for k in ['same_trace_optimal_policy','extra_tx_tdma','wrong_free_actions','policy_regret']:
                r[k]=np.mean([v[k] for v in group])
            r.update({f'seed_{s}':v for s,v in zip(SEEDS,values)})
            means.append(r)
            by_key[name,point]=r
        for domain,points in [('matched9',WEAK_POINTS),('full32',POINTS)]:
            if domain=='full32' and name not in ('archive','onehot','period'):
                continue
            for panel in ('all','a','b','c','c1','c2'):
                subset=[by_key[name,k] for k in points if panel=='all' or k[0].startswith(panel)]
                if not subset:
                    continue
                errors.append(dict(variant=name,domain=domain,panel=panel,points=len(subset),
                         mae_theory=np.mean([abs(v['diff_theory']) for v in subset]),
                         mae_paper=np.mean([abs(v['diff_paper']) for v in subset]),
                         mean_updates=np.mean([v['updates'] for v in subset])))
    save('comparison.csv',means)
    save('errors.csv',errors)
    weak=[]
    for p,x,q in WEAK_POINTS:
        r=dict(panel=p,x=x,q=q/10)
        for name in GROUPS:
            for key in ['mean','sd','updates']:
                r[name+'_'+key]=by_key[name,(p,x,q)][key]
        weak.append(r)
    save('ablation.csv',weak)
    assessments={}
    for name in ('onehot','period'):
        m={point:by_key[name,point] for point in POINTS}
        checks=dict(a_min=min(r['mean'] for k,r in m.items() if k[0]=='a'),
                    b_mae_theory=float(np.mean([abs(r['diff_theory']) for k,r in m.items() if k[0]=='b'])),
                    c1_x2_q03=m['c1',2,3]['mean'],c2_min=min(r['mean'] for k,r in m.items() if k[0]=='c2'),
                    c1_q07=m['c1',2,7]['mean'],c1_q09=m['c1',2,9]['mean'])
        passed=(checks['a_min']>=.99 and checks['b_mae_theory']<=.01 and checks['c1_x2_q03']>=.67
                and checks['c2_min']>=.885 and abs(checks['c1_q07']-.62)<=.01 and abs(checks['c1_q09']-.74)<=.01)
        assessments[name]=dict(measurements=checks,passed=bool(passed))
    accepted=[name for name,assessment in assessments.items() if assessment['passed']]
    passed=bool(accepted)
    selected=accepted[0] if passed else None
    checks=assessments[selected]['measurements'] if passed else None
    info=dict(selected=selected,assessments=assessments,measurements=checks,passed=bool(passed),high_q_tolerance=.01,
              seeds=SEEDS,slots=N,window=W,versions=versions,
              verified_frozen_decisions=sum(r['verified_decisions'] for r in runs),
              new_runs=len(runs)-len(CASES),extra_pilot=len(pilot),audited_models=len(runs),feedback_checks=len(runs)*(N-LAG))
    (OUT/'acceptance.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))
    draw(by_key,errors)
    if not passed:
        raise RuntimeError('Failed P0 gate; see acceptance.json')


def draw(by_key,errors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink='#19354C'
    grid='#DCE4E8'
    colors=['#89949E','#7B5D9C','#DE7745','#C9A01B','#3177AA','#008275']
    plt.rcParams.update({'font.size':10.5,'text.color':ink,'axes.labelcolor':ink,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grid,
                         'xtick.color':ink,'ytick.color':ink,'axes.titlelocation':'left'})
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    fig.subplots_adjust(top=.82,bottom=.11,hspace=.54,wspace=.22,left=.08,right=.965)
    fig.text(.05,.946,'Fig. 5    |    DR-DLMA throughput against the theoretical optimum',size=18,weight='bold')
    fig.text(.05,.908,'ns-3.38   /   mean and sample SD across seeds 42–46   /   last 2,000 of 50,000 slots',size=11)
    panels=[('a','5(a)   TDMA'),('b','5(b)   ALOHA'),('c1','5(c)   Mixed, X = 2'),('c2','5(c)   Mixed, q = 0.1')]
    for ax,(panel,title) in zip(axs.flat,panels):
        keys=[k for k in POINTS if k[0]==panel]
        x=[k[1] if panel in ('a','c2') else k[2]/10 for k in keys]
        for name,label,color in [('archive','Before',colors[0]),('onehot','One-hot',colors[-2]),('period','Improved + period (12k)',colors[-1])]:
            vals=[by_key[name,k] for k in keys]
            ax.errorbar(x,[r['mean'] for r in vals],yerr=[r['sd'] for r in vals],
                        lw=2,marker='o',ms=5,color=color,elinewidth=1.2,capsize=3,label=label)
        ax.plot(x,[r['theory'] for r in vals],'--',color=ink,lw=1.4,label='Theory (Sec. 5)')
        ax.scatter(x,[r['paper_total'] for r in vals],marker='D',s=52,facecolors='none',
                   edgecolors='#C25B2D',label='Published Fig. 5',zorder=6)
        ax.set_xticks(x)
        ax.grid(axis='y',color=grid)
        ax.set_axisbelow(True)
        ax.set_xlabel('TDMA slots per frame' if panel in ('a','c2') else 'ALOHA probability')
        ax.set_ylabel('Packets per slot')
        ax.set_title(title,pad=12,weight='bold')
        dqn=np.mean([abs(by_key['onehot',k]['diff_theory']) for k in keys])
        mae=np.mean([abs(v['diff_theory']) for v in vals])
        ax.text(.99,1.055,f'mae_theory  {dqn:.4f} / {mae:.4f}',ha='right',transform=ax.transAxes)
        ax.margins(y=.13)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.04,.89),ncol=5,frameon=False)
    fig.text(.05,.025,'At X = 2, q = 0.7 / 0.9, Table 2 gives 0.62 / 0.74. Published Fig. 5(c) shows 0.70 / 0.90. MAE order: one-hot / period.')
    fig.savefig(OUT/'throughput.png',dpi=155)
    fig.savefig(OUT/'throughput.svg')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6.8))
    fig.subplots_adjust(left=.1,right=.96,bottom=.17,top=.79)
    fig.text(.05,.93,'Where the policy changes matter',size=19,weight='bold')
    fig.text(.05,.88,'Observed throughput minus theoretical expectation   /   mean ± sample SD over five seeds')
    ax.axhline(0,color=ink,lw=1)
    ax.grid(axis='y',color=grid)
    ax.set_axisbelow(True)
    for j,(name,label) in enumerate(zip(GROUPS,LABELS)):
        vals=[by_key[name,k] for k in WEAK_POINTS]
        ax.errorbar(np.arange(len(vals))+.12*(j-2.5),[v['diff_theory'] for v in vals],
                    yerr=[v['sd'] for v in vals],color=colors[j],fmt='o',capsize=3,ms=5.5,label=label)
    ax.set_xticks(range(len(WEAK_POINTS)),[f'{p}   X={x}' for p,x,q in WEAK_POINTS])
    ax.set_ylabel('Gap to theory (packets per slot)')
    fig.legend(loc='upper left',bbox_to_anchor=(.05,.855),ncol=6,frameon=False)
    fig.text(.06,.06,'a: TDMA only      c1: mixed, q = 0.3      c2: mixed, q = 0.1      Period: one-hot, 12k replay and learned local reward estimates')
    fig.savefig(OUT/'ablation.png',dpi=155)
    plt.close(fig)