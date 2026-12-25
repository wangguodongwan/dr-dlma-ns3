"""Isolated local controllers driving an ns-3 AP through one slotted interface."""
import ctypes as ct
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from fig5.policy import Controller
from model import QNet

HERE=Path(__file__).resolve().parent
N,W=50000,2000
SOURCE=hashlib.sha256(b''.join((HERE/p).read_bytes() for p in
                  ('engine.py','channel.cpp','../../fig5/model.py','../../fig5/policy.py'))).hexdigest()


def manifest(name,epochs,k,c,seed=42):
    return dict(name=name,epochs=epochs,agents=k,seed=seed,slots=N,window=W,source=SOURCE,
                config=c.metadata(),torch=str(torch.__version__),numpy=np.__version__)


def location(meta):
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    c=meta['config']
    tag='continuous' if c['continuous'] else 'nimble'
    return HERE/'runs'/meta['name']/c['variant']/tag/key[:16],key


def traffic(epochs,n,seed):
    delays=np.empty((n,len(epochs[0]['delays'])),np.int32)
    times=np.arange(n)
    stream=np.random.default_rng(np.random.SeedSequence([seed,901])).random(delays.shape)
    tx=np.zeros(n,np.int32)
    for e in epochs:
        sl=slice(e['start'],None)
        delays[sl]=e['delays']
        tx[sl]=0
        for i,start,size in e['tdma']:
            tx[sl]|=(((times[sl]-start)%10<size).astype(np.int32)<<i)
        for i,q in e['aloha']:
            tx[sl]|=((stream[sl,i]<q).astype(np.int32)<<i)
    return delays,tx


def theory(e):
    # Conditional on the TDMA arrival phase, compare one learned sender with none.
    occ=np.zeros(10,int)
    for i,s,x in e['tdma']:
        occ+=((np.arange(10)-s-e['delays'][i])%10<x)
    zero,one=1.,0.
    for i,q in e['aloha']:
        zero,one=zero*(1-q),one*(1-q)+zero*q
    return float(np.where(occ==0,max(zero,one),np.where(occ==1,zero,0.)).mean())


class AP:
    def __init__(self,n,k):
        self.lib=ct.CDLL(str(HERE/'build/ap.so'))
        self.lib.step_ap.argtypes=[ct.c_void_p,ct.c_int]
        self.lib.close_ap.restype=None
        assert self.lib.open_ap(n,k)==0

    def step(self,d,tx):
        packed=self.lib.step_ap(d.ctypes.data,int(tx))
        if packed<0:
            raise ValueError('invalid physical delay')
        return packed&65535,packed>>24,(packed>>16)&255

    def close(self):
        self.lib.close_ap()


def validate(d,tx,mask,count,ack,k):
    n=len(tx)
    m=np.zeros(n,int)
    hits=np.zeros(n,int)
    for i in range(d.shape[1]):
        a=np.flatnonzero(tx&(1<<i))
        r=a+d[a,i]
        r=r[r<n]
        np.bitwise_or.at(m,r,1<<i)
        np.add.at(hits,r,1)
    assert np.array_equal(m,mask) and np.array_equal(hits,count)
    expected=np.zeros(n,int)
    ok=np.flatnonzero(hits==1)
    for i in range(k):
        r=ok+d[ok,i]
        expected[r[r<n]]|=1<<i
    assert np.array_equal(expected,ack),np.flatnonzero(expected!=ack)[:10]


def run(task):
    name,epochs,k,c,seed=task
    meta=manifest(*task)
    folder,key=location(meta)
    if (folder/'summary.json').exists():
        assert json.loads((folder/'summary.json').read_text())['version']==key
        return 'reuse '+str(folder)
    folder.mkdir(parents=True,exist_ok=True)
    controls=[]
    rng=[]
    for i in range(k):
        torch.manual_seed(seed+1009*i)
        np.random.seed(seed+1009*i)
        controls.append(Controller(c,2*epochs[0]['delays'][i]))
        rng.append(np.random.get_state())
    d,tx=traffic(epochs,N,seed)
    ack=np.zeros(N,np.int32)
    mask=np.zeros(N,np.int32)
    count=np.zeros(N,np.int32)
    updated=np.zeros((N,k),np.uint8)
    obs=np.zeros((N,k),np.int8)
    lag=np.zeros((N,k),np.int16)
    beacons=[]
    ap=AP(d.shape[1],k)
    start=time.perf_counter()
    cpu=time.process_time()
    try:
        for t in range(N):
            for i,ctrl in enumerate(controls):
                if k>1:
                    np.random.set_state(rng[i])
                tx[t]|=ctrl.act(t)<<i
                if k>1:
                    rng[i]=np.random.get_state()
            mask[t],count[t],ack[t]=ap.step(d[t],tx[t])
            for i,ctrl in enumerate(controls):
                if k>1:
                    np.random.set_state(rng[i])
                lag[t,i]=ctrl.lag
                if len(ctrl.pending)>ctrl.lag:
                    sent=ctrl.pending[0][1]
                    ok=(int(ack[t])>>i)&1
                    obs[t,i]=(1 if sent else 2)*(1 if ok else -1)
                active=ctrl.control.active
                updated[t,i]=ctrl.receive(t,(int(tx[t])>>i)&1,int(obs[t,i]))
                # While paused, the receiver still uses its previous range estimate.
                # On resumption, ideal beacon exchange returns only its own range.
                # An already training node tracks range each slot.
                resumed=not active and ctrl.control.active
                if ctrl.control.active:
                    new=2*ap.lib.beacon(i)
                    if resumed or new!=ctrl.lag:
                        beacons.append([t,i,ctrl.lag,new,'resume' if resumed else 'active'])
                    if new!=ctrl.lag:
                        ctrl.reset_link(new)
                        ctrl.control.history.clear()
                if k>1:
                    rng[i]=np.random.get_state()
    finally:
        elapsed=time.perf_counter()-start
        cpu=time.process_time()-cpu
        ap.close()
    validate(d,tx,mask,count,ack,k)
    for i,ctrl in enumerate(controls):
        assert ctrl.agent.updates==updated[:,i].sum()>0
        assert all(torch.isfinite(p).all() for p in ctrl.agent.net.parameters())
        torch.save(ctrl.agent.net.state_dict(),folder/f'policy_{i}.pt')
    np.savez_compressed(folder/'trace.npz',tx=tx,mask=mask,count=count,ack=ack,updated=updated,obs=obs,lag=lag)
    result=dict(meta,version=key,seconds=elapsed,cpu=cpu,beacons=beacons,
                updates=updated.sum(axis=0).tolist(),agents_info=[a.extra() for a in controls],
                total=float((count[-W:]==1).mean()),all_slots=float((count==1).mean()))
    tmp=folder/'summary.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(folder/'summary.json')
    return (name,c.variant,'continuous' if c.continuous else 'nimble',seed,result['total'],
            result['updates'],round(elapsed,2),beacons)


def check():
    # Delay shortening creates a double arrival, including from a single sender.
    rng=np.random.default_rng(173)
    for k,n in [(1,3),(5,9),(4,4)]:
        size=3000
        d=np.tile(np.arange(1,n+1,dtype=np.int32),(size,1))
        d[800:1800,0]=3
        d[1800:,0]=2
        tx=rng.integers(0,1<<n,size,dtype=np.int32)
        tx[1799:1801]=1
        ap=AP(n,k)
        try:
            values=np.asarray([ap.step(delay,a) for delay,a in zip(d,tx)])
        finally:
            ap.close()
        validate(d,tx,*values.T,k)
        assert values[1802,1]>=2
    print('AP tests passed: 9000 slots including simultaneous arrivals, movement and delayed feedback')


def execute(tasks,jobs):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in as_completed([pool.submit(run,t) for t in tasks]):
            print(f.result(),flush=True)