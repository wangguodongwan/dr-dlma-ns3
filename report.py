"""Summarize the 50k-slot experiments, independently checking the raw rewards."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from environment import HERE, SOURCE

RESULTS = HERE/'results'
WINDOW = 2000


def read_rewards(folder, legacy=False):
    suffix = '_len5e4_M40.txt' if legacy else '.txt'
    array = np.stack([np.loadtxt(folder/(key+suffix)) for key in ('agent', 'TDMA')])
    assert array.shape == (2, 50000) and np.isin(array, (0,1)).all()
    assert array.sum(0).max() == 1
    return array


def moving(array):
    cs = np.r_[0, array.sum(axis=0).cumsum()]
    i = np.arange(1, len(cs))
    return (cs[i] - cs[np.maximum(i-WINDOW, 0)]) / np.minimum(i, WINDOW)


def run(mode, used, suffix=''):
    return read_run(RESULTS/f'ns3-{mode}-x{used}-s42-n50000{suffix}')


def read_run(folder):
    raw = read_rewards(folder)
    stats = json.loads((folder/'summary.json').read_text())
    trace = np.loadtxt(folder/'trace.csv', delimiter=',', skiprows=1, usecols=(0,4,5,6,7))
    assert np.array_equal(trace[:,0], np.arange(50000))
    assert np.array_equal(trace[:,1:3].T, raw)
    assert np.allclose(trace[:,3], moving(raw), atol=1e-7)
    assert trace[:,4].sum() == stats['updates']
    assert np.isclose(stats['total'], raw[:,-WINDOW:].sum()/WINDOW)
    stats['pauses'] = int(np.sum(np.diff(trace[:,4]) == -1))
    stats['resumes'] = int(np.sum(np.diff(trace[:,4]) == 1))-1
    return stats, raw


def main():
    github, gh_raw = run('github', 9)
    original = read_rewards(RESULTS/'original-torch-s42'/'rewards', True)
    archive = read_rewards(SOURCE/'rewards', True)
    paper = [run('paper', i) for i in range(11)]
    rows = [r for r, _ in paper]
    with (RESULTS/'fig5a.csv').open('w', newline='') as file:
        fields = 'used agent tdma total optimum updates pauses resumes slots seed'.split()
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

    comparison = {
        'window': WINDOW, 'slots': 50000, 'seed': 42, 'tdma_used': 9,
        'archive_total': moving(archive)[-1], 'original_torch_total': moving(original)[-1],
        'github_ns3_total': github['total'], 'paper_ns3_total': rows[9]['total'],
        'original_torch_vs_github_ns3_different_reward_slots':
            int((original != gh_raw).any(axis=0).sum()),
        'x1_nimble': rows[1]['total'],
        'x1_continuous': run('paper', 1, '-continuous')[0]['total'],
    }
    (RESULTS/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    print(comparison)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    fig.suptitle('DR-DLMA and TDMA   /   ns-3.38', x=.01, ha='left', weight='bold', fontsize=17)
    for ax in (left, right):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.23)
        ax.set_axisbelow(True)
        ax.axhline(1, ls='--', color='#687684', lw=1.1)
    left.set_title('A   |   Learning with 9 occupied slots', loc='left', pad=13)
    for raw, label, color in [(archive,'Repository sample','#8b94a1'), (gh_raw,'GitHub mode','#15619a'),
                              (paper[9][1],'Paper mode','#008669')]:
        left.plot(np.arange(1,10001), moving(raw)[:10000], label=label, color=color, lw=1.6)
    left.set(xlim=(0,10000), ylim=(0,1.04), xlabel='Slot (first 10,000 shown)',
             ylabel='Throughput, rolling 2,000 slots')
    left.legend(frameon=False, loc='lower right')
    right.set_title('B   |   Paper mode across TDMA loads', loc='left', pad=13)
    totals = [row['total'] for row in rows]
    right.plot(range(11), totals, marker='o', color='#008669', lw=1.8)
    lo = min(totals)
    right.set(xticks=range(11), xlabel='TDMA slots per 10-slot frame',
              ylabel='Throughput, last 2,000 slots', ylim=(min(lo-.026,.90),1.019))
    right.annotate(f'{lo:.4f}', (totals.index(lo),lo), xytext=(0,-17), textcoords='offset points',
                   ha='center', weight='bold', color='#005a46')
    right.text(.98,.94,'Optimum = 1', ha='right', va='top', color='#586571', transform=right.transAxes)
    fig.supxlabel('50,000 slots per run    /    single seed 42 for new runs    /    one-way delays 5 and 8 slots',
                  fontsize=10, color='#475567')
    fig.savefig(RESULTS/'throughput.png', dpi=140)


def sweep():
    import torch
    from model import QNet,preset
    out=HERE/'stages/root'
    folders=json.loads((out/'latest.json').read_text())
    assert len(folders)==11
    rows=[]
    matched=0
    for x,path in enumerate(folders):
        folder=HERE/path
        stats,_=read_run(folder)
        assert stats['used']==x and stats['version'].startswith(folder.parent.name)
        cfg=stats['config']
        net=QNet(cfg['input_size'])
        net.load_state_dict(torch.load(folder/'policy.pt',weights_only=True))
        assert all(torch.isfinite(v).all() for v in net.parameters())
        if cfg==preset('onehot').metadata() and stats['seed']==42:
            meta=HERE/'stages/results/acceptance.json'
            if meta.exists():
                version=json.loads(meta.read_text())['versions']['onehot']
                ref=HERE/'stages/runs/improved/onehot'/version[:12]/f'a_x{x:02}_q00_s42'
                with np.load(ref/'trace.npz') as t:
                    trace=np.loadtxt(folder/'trace.csv',delimiter=',',skiprows=1,usecols=(1,4,5,7),dtype=int)
                    assert np.array_equal(trace,np.column_stack([t['action'],t['mask']==1,t['mask']==2,t['updated']]))
                    matched+=len(trace)
        rows.append({k:stats[k] for k in ('mode','variant','used','seed','agent','tdma','total','updates','version')})
    with (out/'sweep.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Root sweep verified:',len(rows),'points, cross-checked against Fig. 5:',matched,'slots')


if __name__ == '__main__':
    import sys
    main()
    if '--sweep' in sys.argv:
        sweep()