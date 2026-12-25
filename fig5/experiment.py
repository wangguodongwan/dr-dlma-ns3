"""Fig. 5. Controller inputs are only local actions and delayed success feedback."""
import argparse
import ctypes as ct
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import os
import time

import numpy as np
import torch
from model import Nimble, options, configure, preset
from policy import Controller

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
N, W, LAG = 50000, 2000, 10
SEEDS = (42,43,44,45,46)
# q is stored in tenths to avoid float names.
POINTS = ([('a',x,0) for x in range(11)] + [('b',0,q) for q in range(11)]
          + [('c1',2,q) for q in range(1,10,2)] + [('c2',x,1) for x in range(1,10,2)])
CASES = [(p,x,q,s) for s in SEEDS for p,x,q in POINTS]
VERSION = hashlib.sha256(b''.join((ROOT/name).read_bytes() for name in
                                  ['model.py','channel.cpp','experiment.py','policy.py'])).hexdigest()
MASK2OBS = ( -2, 1, 2, -1, 2, -1, -2, -1 )
# Waiting + no success is indistinguishable from idle when the two other nodes collide.
def optimum(x,q10):
    q=q10/10
    return (x/10)*(1-q) + (1-x/10)*max(q,1-q)


def location(case):
    p,x,q,s=case
    return RUNS / f'{p}_x{x:02}_q{q:02}_s{s}'


def aloha_trace(q,seed,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed, 501]))
    return (rng.random(n+8)<q/10).astype(np.uint8)


def start(p,x,aloha):
    lib=ct.CDLL(str(ROOT/'build/fig5.so'))
    lib.fig_start.argtypes=[ct.c_int,ct.c_int,ct.c_void_p]
    lib.fig_step.argtypes=[ct.c_int,ct.c_int]
    lib.fig_close.restype=None
    if lib.fig_start({'a':0,'b':1,'c1':2,'c2':2}[p],x,aloha.ctypes.data):
        raise RuntimeError('Cannot initialize ns-3 or invalid propagation delays')
    return lib


def validate(case,actions,aloha,mask):
    p,x,q,seed=case
    t=np.arange(len(mask)-LAG)
    tdma=((t+5-8)%10>=10-x).astype(int)
    da=8 if p=='b' else 6
    foreign=aloha[t+8+5-da] if p!='a' else 0
    expected=actions[t]+2*tdma+4*foreign
    assert np.all(mask[:LAG]==-1)
    assert np.array_equal(mask[LAG:],expected),case
    return int(len(expected))


def check():
    rng=np.random.default_rng(128)
    total=0
    for p,x,q in POINTS:
        n=2500
        a=rng.integers(0,2,n)
        b=aloha_trace(q,42,n)
        env=start(p,x,b)
        try:
            m=np.array([-1]+[env.fig_step(int(i),int(j)) for i,j in zip(a,b[8:])][:-1])
        finally:
            env.fig_close()
        total+=validate((p,x,q,42),a,b,m)
    print('Passed',len(POINTS),'cases,',total,'aligned feedback checks',flush=True)


ARCHIVE='4afe68c25bd22220aa85fdd551320cb519a88e3d25ac656a966fa085d6d624fe'
BASE=ROOT.parent/'stages'
WEAK=[k for k in CASES if k[0]=='c2' or k[:3]==('c1',2,3) or (k[0]=='a' and k[1] in (1,6,9))]


def version(c):
    body=dict(code=VERSION,config=c.metadata(),lag=LAG,window=W,slots=N,seeds=SEEDS)
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()


def target(case,c):
    return BASE/'runs'/c.mode/c.variant/version(c)[:12]/location(case).name


def complete(case,c=None):
    folder=location(case) if c is None else target(case,c)
    return (all((folder/name).is_file() for name in ['summary.json','trace.npz','policy.pt'])
            and json.loads((folder/'summary.json').read_text())['version']==(ARCHIVE if c is None else version(c)))


def simulate(case,c):
    p,x,q,seed=case
    tick=time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    ctrl=Controller(c,LAG)
    agent=ctrl.agent
    a=np.zeros(N,np.uint8)
    b=aloha_trace(q,seed,N)
    mask=np.full(N,-1,np.int8)
    updated=np.zeros(N,np.uint8)
    last=-1
    env=start(p,x,b)
    try:
        for t in range(N):
            action=ctrl.act(t)
            a[t]=action
            m=last
            last=env.fig_step(action,int(b[t+8]))
            mask[t]=m
            updated[t]=ctrl.receive(t,action,0 if m<0 else MASK2OBS[m])
    finally:
        env.fig_close()
    validate(case,a,b,mask)
    assert agent.updates==updated.sum()>0 and all(torch.isfinite(y).all() for y in agent.net.parameters())
    rewards=np.isin(mask,[1,2,4])
    counts=np.bincount(mask[-W:],minlength=8)
    result=dict(panel=p,x=x,q=q/10,seed=seed,slots=N,window=W,total=float(rewards[-W:].mean()),
                agent=counts[1]/W,tdma=counts[2]/W,aloha=counts[4]/W,
                collisions=int(counts[[3,5,6,7]].sum()),idle=int(counts[0]),
                all_slots=float(rewards.mean()),last_10000=float(rewards[-10000:].mean()),
                updates=agent.updates,loss=agent.loss,theory=optimum(x,q),
                seconds=round(time.monotonic()-tick,3),version=version(c),source=VERSION,
                config=c.metadata(),lag=LAG,torch=str(torch.__version__),numpy=np.__version__,
                **ctrl.extra())
    folder=target(case,c)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'trace.npz',action=a,aloha_from_minus8=b,mask=mask,updated=updated)
    torch.save(agent.net.state_dict(),folder/'policy.pt')
    tmp=folder/'summary.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(folder/'summary.json')
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=10)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--mode',choices=['strict-paper','improved'],default='strict-paper')
    parser.add_argument('--suite',choices=['weak','full','ablate','gate'],default='full')
    parser.add_argument('--continuous',action='store_true')
    options(parser)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
    if args.check:
        return
    if args.suite=='ablate':
        tasks=[(case,preset(name)) for case in WEAK for name in ('strict','nimble','adam','onehot')]
    elif args.suite=='gate':
        tasks=[(case,preset('period')) for case in WEAK+[k for k in CASES if k not in WEAK]]
    else:
        c=configure(args)
        tasks=[(case,c) for case in (WEAK if args.suite=='weak' else CASES)]
    pending=[(case,c) for case,c in tasks if args.force or not complete(case,c)]
    print(f'{len(pending)} pending; {args.jobs} workers; torch {torch.__version__}; numpy {np.__version__}; {VERSION}')
    tick=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(simulate,*job) for job in pending]
        for n,task in enumerate(as_completed(futures),len(tasks)-len(pending)+1):
            r=task.result()
            print(f"{n:3}/{len(tasks)} {time.monotonic()-tick:.1f}s {r['config']['variant']} {r['panel']} X={r['x']} q={r['q']} seed={r['seed']} T={r['total']:.4f} updates={r['updates']}",flush=True)
    assert all(complete(case,c) for case,c in tasks)
    print('All simulations complete')


if __name__=='__main__':
    main()