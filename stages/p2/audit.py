"""Recompute AP arrivals and the local feedback actually seen by each learner."""
import json
import numpy as np
import torch
from engine import HERE,manifest,location,traffic,validate,theory,N,W,QNet
from fig5.tables import write_rows

OUT=HERE/'results'


def audit(task):
    name,epochs,k,c,seed=task
    meta=manifest(*task)
    folder,key=location(meta)
    row=json.loads((folder/'summary.json').read_text())
    assert all(row[field]==v for field,v in meta.items()) and row['version']==key
    d,others=traffic(epochs,N,seed)
    with np.load(folder/'trace.npz') as data:
        tx,mask,count,ack,updated,obs,lag=[data[field] for field in ['tx','mask','count','ack','updated','obs','lag']]
    assert np.array_equal((tx>>k)<<k,others)
    validate(d,tx,mask,count,ack,k)
    ok=count==1
    assert np.isclose(ok[-W:].mean(),row['total']) and np.isclose(ok.mean(),row['all_slots'])
    assert updated.sum(0).tolist()==row['updates']
    tick=np.arange(N)
    for i in range(k):
        net=QNet(c.dim)
        net.load_state_dict(torch.load(folder/f'policy_{i}.pt',weights_only=True))
        assert torch.isfinite(net(torch.ones((1,c.dim)))).all()
        active=np.ones(N,bool)
        last_resume=None
        resumes=[]
        for t,event,avg,eps,updates in row['agents_info'][i]['events']:
            assert not c.continuous and updated[:t+1,i].sum()==updates
            assert event==('pause' if active[t] else 'resume')
            assert np.isclose((obs[t-W+1:t+1,i]>0).mean(),avg)
            if event=='pause':
                assert updates>=c.min_updates
                assert last_resume is None or t-last_resume>=W
            else:
                assert eps>=c.retrain_eps
                last_resume=t
                resumes.append(t)
            active[t+1:]=event=='resume'
        estimate=np.full(N,2*d[0,i])
        origin=np.zeros(N,int)
        calls=[]
        for t,j,old,new,why in row['beacons']:
            if j!=i:
                continue
            assert new==2*d[t,i] and old==estimate[t]
            if why=='resume':
                calls.append(t)
            else:
                assert active[t] and new!=old
            if old!=new:
                estimate[t+1:]=new
                origin[t+1:]=t+1
        assert calls==resumes and np.array_equal(lag[:,i],estimate)
        r=tick-estimate
        sent=(tx[np.maximum(0,r)]>>i)&1
        expected=np.where(r<origin,0,(2-sent)*np.where(ack&(1<<i),1,-1))
        assert np.array_equal(expected,obs[:,i])
        valid=(tick>=c.warmup)&(tick-origin>=2*estimate)&active&((tick-c.warmup)%c.stride==0)
        assert np.array_equal(valid,updated[:,i])
    return row,ok,mask


def smooth(y):
    cs=np.r_[0,np.cumsum(y)]
    t=np.arange(1,len(cs))
    return (cs[t]-cs[np.maximum(t-W,0)])/np.minimum(t,W)


def metrics(row,ok):
    return dict(scenario=row['name'],mode=row['config']['mode'],variant=row['config']['variant'],
                mechanism='continuous' if row['config']['continuous'] else 'nimble',
                seed=row['seed'],total=row['total'],theory=theory(row['epochs'][-1]),
                full_run=row['all_slots'],updates=sum(row['updates']),seconds=row['seconds'],cpu=row['cpu'],
                version=row['version'])


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left',
                         'axes.titleweight':'bold','axes.labelcolor':'#19354c','text.color':'#19354c',
                         'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
    return plt