"""Audit the saved simulations and produce all tables without rerunning training."""
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from experiment import (ROOT, CASES, POINTS, SEEDS, N, W, LAG, VERSION,
                        location, complete, optimum, validate, aloha_trace, target, ARCHIVE)
from model import QNet, advance

OUT = ROOT/'results'


from tables import write_rows


def write_table(name,rows):
    write_rows(OUT/name,rows,7)


def check_original():
    # Compare all per-slot state-independent outcomes from the earlier project.
    checked = 0
    for x in range(11):
        case = ('a', x, 0, 42)
        old = ROOT.parent/'results'/f'ns3-paper-x{x}-s42-n50000'/'trace.csv'
        if not complete(case) or not old.exists():
            continue
        original = np.loadtxt(old, delimiter=',', skiprows=1, usecols=(1,3,4,5,7),dtype=int)
        with np.load(location(case)/'trace.npz') as tr:
            m = tr['mask']
            obs = np.select([m<0,m==0,m==1,m==2],[0,-2,1,2],default=-1)
            now = np.column_stack((tr['action'],obs,m==1,m==2,tr['updated']))
        if not np.array_equal(original, now):
            raise ValueError(f'baseline mismatch {x} in {np.sum((original!=now).any(axis=1))} slots')
        checked+=len(now)
    return checked


def verify_frozen_policy(network, cfg, record, m, actions):
    """Rebuild inference from delayed binary success feedback and own actions only."""
    if not cfg or not cfg.pause_greedy or not record['events']:
        return 0
    when,kind,*_=record['events'][-1]
    if kind!='pause' or when+1>=N:
        return 0
    delta=record['phase_advantage']
    import math
    checked=0
    with torch.no_grad():
        for t in range(max(when+1,N-500),N,17):
            state=np.zeros(cfg.dim,np.float32)
            for j in range(t-cfg.history,t):
                sent=int(actions[j-LAG])
                ok=int(m[j]) in (1,2,4)
                obs=(1 if ok else -1) if sent else (2 if ok else -2)
                state=advance(state,sent,obs)
            q=network(torch.as_tensor(state))
            decision=(int(delta[t%len(delta)]+cfg.residual_bound*math.tanh(float(q[1]-q[0]))>0)
                      if delta else int(q.argmax()))
            assert decision==actions[t],(record['panel'],t,decision,actions[t])
            checked+=1
    return checked


def audit(case, network, cfg=None):
    p,x,q,s=case
    folder=location(case) if cfg is None else target(case,cfg)
    assert complete(case,cfg), folder
    r=json.loads((folder/'summary.json').read_text())
    if cfg is not None:
        assert r['config']==cfg.metadata()
        assert r['lag']==LAG and r['source']==VERSION
        # The time of each event is after the decision and update of that slot.
        active=True
        last_resume=None
        for slot,kind,avg,epsilon,updates in r['events']:
            assert kind==('pause' if active else 'resume')
            if kind=='pause':
                assert updates>=cfg.min_updates
                if last_resume is not None:
                    assert slot-last_resume>=cfg.window
            else:
                last_resume=slot
                assert epsilon>=cfg.retrain_eps
            active=not active
    assert (r['panel'],r['x'],r['q'],r['seed'])==(p,x,q/10,s)
    assert r['slots']==N and r['window']==W and np.isfinite(r['loss'])
    with np.load(folder/'trace.npz') as trace:
        a,b,m,u=[trace[key] for key in ('action','aloha_from_minus8','mask','updated')]
    assert a.size==m.size==u.size==N and b.size==N+8
    assert np.array_equal(aloha_trace(q,s,N),b)
    assert validate(case,a,b,m)==N-LAG
    if cfg is not None:
        active=np.ones(N,dtype=bool)
        reward=np.isin(m,[1,2,4])
        for slot,kind,avg,epsilon,updates in r['events']:
            assert np.isclose(avg,reward[slot-W+1:slot+1].mean())
            assert u[:slot+1].sum()==updates
            active[slot+1:]=kind=='resume'
        tick=np.arange(N)
        assert np.array_equal(u,active & (tick>=cfg.warmup) & ((tick-cfg.warmup)%cfg.stride==0))
        if cfg.period_limit:
            if r['phase_advantage'] is None:
                assert last_resume is not None and N-last_resume<=2*cfg.period_interval
            else:
                assert 1<=len(r['phase_advantage'])<=cfg.period_limit
    assert u.sum()==r['updates']>0 and not u[:201].any()
    assert np.isin(a,[0,1]).all() and np.isin(u,[0,1]).all()
    success=np.isin(m,[1,2,4])
    assert np.isclose(success.mean(),r['all_slots'])
    assert np.isclose(success[-10000:].mean(),r['last_10000'])
    assert success[-W:].sum()+r['idle']+r['collisions']==W
    assert np.isclose(success[-W:].mean(),r['total'])
    for name,bit in [('agent',1),('tdma',2),('aloha',4)]:
        assert np.isclose((m[-W:]==bit).mean(),r[name])
    assert (m[-W:]==0).sum()==r['idle']
    # Two sources or more transmitting together always cause loss, including
    # TDMA+ALOHA with a silent agent. The agent only learns that no ACK arrived.
    assert np.isin(m[-W:],[3,5,6,7]).sum()==r['collisions']
    assert np.isclose(r['theory'],optimum(x,q))
    network.load_state_dict(torch.load(folder/'policy.pt',weights_only=True,map_location='cpu'))
    with torch.no_grad():
        assert torch.isfinite(network(torch.ones((1,network.layers[0].in_features)))).all()
    if cfg is not None:
        r['verified_decisions']=verify_frozen_policy(network,cfg,r,m,a)
    r['tail_mandatory_collisions']=int(np.isin(m[-W:],[6,7]).sum())
    r['tail_avoidable_collisions']=r['collisions']-r['tail_mandatory_collisions']
    r['tail_agent_attempts']=int((m[-W:]&1).sum())
    r['tail_aloha_attempts']=int(((m[-W:]&4)>0).sum())
    r['tail_tdma_attempts']=int(((m[-W:]&2)>0).sum())
    r['tail_success_packets']=int(success[-W:].sum())
    # Offline diagnostic only. The policy never receives these masks.
    occupied=(m[-W:]&2)!=0
    tx=(m[-W:]&1)!=0
    aloha=(m[-W:]&4)!=0
    best_tx=(~occupied)&(q<5)
    reference=occupied.astype(int)+best_tx+aloha
    r['same_trace_optimal_policy']=float((reference==1).mean())
    r['extra_tx_tdma']=int((tx&occupied).sum())
    r['wrong_free_actions']=int(((tx!=best_tx)&~occupied).sum()) if q!=5 else 0
    r['policy_regret']=(r['extra_tx_tdma']*(1-q/10)+r['wrong_free_actions']*abs(1-q/5))/W
    r.pop('version')
    history=success.reshape(-1,W).mean(axis=1)
    return r,history


def main():
    torch.set_num_threads(1)
    if '--stages' in sys.argv:
        from comparison import compare
        compare(audit)
        return
    network=QNet()
    baseline=check_original()
    print('Aligned with original TDMA traces:',baseline)
    if '--baseline' in sys.argv:
        return
    raw,blocks=[],[]
    for case in CASES:
        r,history=audit(case,network)
        raw.append(r)
        for j,v in enumerate(history):
            blocks.append(dict(panel=r['panel'],x=r['x'],q=r['q'],seed=r['seed'],
                               slot_start=j*W,slot_end=(j+1)*W-1,total=v))
    assert len(raw)==160 and len(blocks)==4000
    write_table('runs.csv',raw)
    write_table('blocks.csv',blocks)
    with (ROOT/'reference'/'paper.csv').open() as f:
        refs={(r['panel'],int(r['x']),float(r['q'])):r for r in csv.DictReader(f)}
    assert len(refs)==32
    rows=[]
    for p,x,q in POINTS:
        key=(p,x,q/10)
        ref=refs[key]
        group=[r for r in raw if (r['panel'],r['x'],r['q'])==key]
        assert [r['seed'] for r in group]==list(SEEDS)
        values=np.array([r['total'] for r in group])
        paper=float(ref['paper_total'])
        theory=optimum(x,q)
        mu=values.mean()
        row=dict(panel=p,x=x,q=q/10,paper_total=paper,paper_optimal=float(ref['paper_optimal']),
                 theory=theory,mean=mu,sd=values.std(ddof=1),minimum=values.min(),
                 maximum=values.max(),diff_paper=mu-paper,diff_theory=mu-theory)
        for name in ('agent','tdma','aloha','idle','collisions','tail_mandatory_collisions',
                     'tail_avoidable_collisions','updates','all_slots','last_10000'):
            row['mean_'+name]=np.mean([r[name] for r in group])
        row.update({f'seed_{s}':v for s,v in zip(SEEDS,values)})
        rows.append(row)
    write_table('comparison.csv',rows)
    summary=[]
    for panel in ('a','b','c1','c2','c','all'):
        subset=[r for r in rows if r['panel'].startswith(panel) or panel=='all']
        worst=max(subset,key=lambda r:abs(r['diff_paper']))
        summary.append(dict(panel=panel,points=len(subset),runs=len(subset)*len(SEEDS),
                           mae_theory=np.mean([abs(r['diff_theory']) for r in subset]),
                           mae_paper=np.mean([abs(r['diff_paper']) for r in subset]),
                           mean_sd=np.mean([r['sd'] for r in subset]),
                           max_error_paper=abs(worst['diff_paper']),worst_x=worst['x'],worst_q=worst['q']))
    write_table('errors.csv',summary)
    checks=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
                pytorch=str(torch.__version__),sha256=ARCHIVE,seeds=SEEDS,unique_points=len(rows),
                runs=len(raw),slots=N*len(raw),aligned_feedback_checks=(N-LAG)*len(raw),
                policies_loaded=len(raw),baseline_slots_matched=baseline,window=W,verified=True)
    (OUT/'audit.json').write_text(json.dumps(checks,indent=2))
    print(checks)

if __name__=='__main__':
    main()