"""Section 6.1.3: explicit ideal-slot approximations, not full protocol stacks.

All uplink RTS and DATA pass through the same ns-3 AP. One dedicated reliable
return channel carries grants and feedback. No fitted throughput constants.
"""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
from engine import AP,N,W,HERE,validate
from homogeneous import D

RTS,DATA=1,2
WIDTHS=(2,4,8)


def simulate(protocol,cw,seed=42):
    n=len(D)
    delays=np.tile(np.asarray(D,dtype=np.int32),(N,1))
    rng=np.random.default_rng(seed)
    sends=np.zeros((N,n),np.uint8)
    result=np.zeros((N,3),np.int32)
    success=np.zeros(N,np.uint8)
    tx=np.zeros(N,np.int32)
    replies=np.zeros(N,np.int16)  # CTS positive, ACK negative, one-based node index
    ap=AP(n,n)
    def step(t):
        tx[t]=sum(1<<i for i in range(n) if sends[t,i])
        m,h,ack=ap.step(delays[t],tx[t])
        result[t]=m,h,ack
        if h!=1:
            return None
        i=m.bit_length()-1
        packet=sends[t-D[i],i]
        assert packet in (RTS,DATA)
        success[t]=int(packet==DATA)
        return i,packet

    try:
        if protocol=='sfama':
            # Round boundaries are separated by max propagation plus one frame.
            # A receiver answers the first decodable RTS in a contention slot.
            width=max(D)+1
            timers=rng.integers(cw,size=n)
            phase='request'
            winner=None
            for t in range(N):
                if t%width==0:
                    if phase=='request':
                        winner=None
                        contenders=timers==0
                        timers[~contenders]-=1
                        sends[t,contenders]=RTS
                    elif phase=='cts' and winner is not None:
                        replies[t]=winner+1
                    elif phase=='data':
                        sends[t,winner]=DATA
                    elif phase=='ack':
                        replies[t]=-winner-1
                rec=step(t)
                if rec and rec[1]==RTS and winner is None:
                    winner=rec[0]
                if t%width==width-1:
                    if phase=='request':
                        phase='cts'
                    elif phase=='cts':
                        timers[contenders]=rng.integers(cw,size=int(contenders.sum()))
                        phase='data' if winner is not None else 'request'
                    elif phase=='data':
                        phase='ack'
                    else:
                        phase='request'
        elif protocol=='dots':
            # Local, timestamped calendars predict AP arrivals of RTS and DATA.
            # They are populated only after overhearing a request or a grant.
            notify=defaultdict(list)
            calendar=[set() for _ in D]
            ready=rng.integers(cw,size=n)
            planned=np.full(n,-1)
            for t in range(N):
                for j,when in notify.pop(t,[]):
                    calendar[j].add(when)
                for i,d in enumerate(D):
                    if t==planned[i]:
                        sends[t,i]=DATA
                        ready[i]=t+2*d+2+rng.integers(cw)
                    elif t>=ready[i]:
                        arrival=t+d
                        future=arrival+2+2*d
                        if arrival in calendar[i] or future in calendar[i]:
                            continue
                        sends[t,i]=RTS
                        ready[i]=t+2*d+2+rng.integers(cw)
                        for j,dj in enumerate(D):
                            if i==j:
                                continue
                            heard=t+abs(d-dj)+1
                            notify[heard].extend([(j,arrival),(j,future)])
                rec=step(t)
                if rec and t+1<N:
                    i,packet=rec
                    if packet==RTS:
                        replies[t+1]=i+1
                        planned[i]=t+2+D[i]
                        for j,dj in enumerate(D):
                            notify[t+2+dj].append((j,planned[i]+D[i]))
                    else:
                        replies[t+1]=-i-1
        else:
            raise ValueError(protocol)
    finally:
        ap.close()
    validate(delays,tx,*result.T,n)
    data=np.zeros(N,int)
    for i,d in enumerate(D):
        data[d:]+=sends[:-d,i]==DATA
        times=np.flatnonzero(sends[:,i]==DATA)
        grant=times-(max(D)+1 if protocol=='sfama' else d+1)
        assert (grant>=0).all() and (replies[grant]==i+1).all()
        rts=grant-(max(D)+1 if protocol=='sfama' else d+1)
        assert (sends[rts,i]==RTS).all()
    assert np.array_equal(success,(data==1)&(result[:,1]==1))
    assert success.sum()>0 and (replies<0).sum()>=success.sum()-1
    params=dict(protocol=protocol,backoff_choices=cw,seed=seed,slots=N,window=W,delays=D,
                packet_slots=1,guard_slots=0,dedicated_downlink=True)
    digest=hashlib.sha256(Path(__file__).read_bytes()+(HERE/'channel.cpp').read_bytes()+
                          json.dumps(params,sort_keys=True).encode()).hexdigest()
    path=HERE/'runs/7'/protocol/digest[:16]
    path.mkdir(parents=True,exist_ok=True)
    row=dict(params,version=digest,success=int(success.sum()),rts=int((sends==RTS).sum()),
             cts=int((replies>0).sum()),acks=int((replies<0).sum()),data=int((sends==DATA).sum()),
             collisions=int((result[:,1]>1).sum()),total=float(success[-W:].mean()),full_run=float(success.mean()))
    np.savez_compressed(path/'trace.npz',sends=sends,replies=replies,arrivals=result,success=success)
    (path/'summary.json').write_text(json.dumps(row,indent=2))
    return row,success


if __name__=='__main__':
    for name in ['sfama','dots']:
        for cw in WIDTHS:
            entry,_=simulate(name,cw)
            print(name,cw,entry['total'],entry['full_run'])