"""Diagnose aggregate versus per-agent performance from raw multi-node packet traces."""
import json
import numpy as np
from engine import location,manifest,W,N,HERE
from fig5.tables import write_rows
import homogeneous
import static


def diagnose():
    records=[]
    for task in static.tasks('6')+homogeneous.tasks():
        name,epochs,k,config,seed=task
        folder,version=location(manifest(*task))
        s=json.loads((folder/'summary.json').read_text())
        assert s['version']==version
        with np.load(folder/'trace.npz') as f:
            mask,count,tx=f['mask'],f['count'],f['tx']
        for start in list(range(0,N,10000))+[N-W]:
            end=min(N,start+10000)
            y=mask[start:end]
            hits=count[start:end]
            successes=np.array([np.sum((hits==1)&(y==1<<i)) for i in range(k)])
            assert np.sum(successes)==np.sum((hits==1)&((y&((1<<k)-1))!=0))
            attempts=np.array([np.sum((y&(1<<i))!=0) for i in range(k)])
            total=np.sum(hits==1)
            external=y>>k
            assert len(epochs)==1  # fixed delay, at most one arrival per source
            silent=np.sum((external!=0)&((external&(external-1))==0))
            lost=np.sum((external!=0)&((external&(external-1))==0)&(hits>1))
            assert total-silent==successes.sum()-lost
            assert total+np.sum(hits==0)+np.sum(hits>1)==end-start
            if start==N-W:
                assert np.isclose(total/W,s['total'])
            fairness=float(successes.sum()**2/(k*(successes@successes))) if successes.sum() else ''
            records.append(dict(figure=name,variant=config.variant,first=start,last=end-1,
                total=total/(end-start),silent_total=silent/(end-start),net_dr=(total-silent)/(end-start),external_lost=lost,successes=total,idle=np.sum(hits==0),collisions=np.sum(hits>1),
                dr_successes=successes.sum(),dr_served=np.sum(successes>0),jain_dr=fairness,
                attempts_by_agent=' '.join(map(str,attempts)),lost_by_agent=' '.join(map(str,attempts-successes)),success_by_agent=' '.join(map(str,successes))))
    write_rows(HERE/'results/distributed.csv',records)
    for row in records:
        if row['first']==N-W:
            print(row)


if __name__=='__main__':
    diagnose()