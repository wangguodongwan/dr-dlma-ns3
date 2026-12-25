"""Unpack one run for inspection, e.g. python export_trace.py c1_x02_q07_s42."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run_id',choices=sorted(p.name for p in (base/'runs').glob('*') if p.is_dir()),metavar='RUN_ID')
args=parser.parse_args()
run=base/'runs'/args.run_id
params=json.loads((run/'summary.json').read_text())
output=base/'results'/f'{run.name}_trace.csv'
with np.load(run/'trace.npz') as trace:
    a,b,m,u=[trace[key] for key in ('action','aloha_from_minus8','mask','updated')]
w=params['window']
success=np.isin(m,[1,2,4])
sums=np.r_[0,success.cumsum()]
with output.open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('slot action tdma_tx aloha_tx feedback_for arrival_mask obs agent tdma aloha collision idle throughput updated'.split())
    for t,mask in enumerate(m):
        obs=0 if mask<0 else (-2,1,2,-1,2,-1,-2,-1)[mask]
        avg=(sums[t+1]-sums[max(0,t+1-w)])/min(t+1,w)
        writer.writerow([t,a[t],int(t%10>=10-params['x']),b[t+8],t-10 if t>=10 else '',mask,
                         obs,int(mask==1),int(mask==2),int(mask==4),int(mask in (3,5,6,7)),
                         int(mask==0),round(avg,7),u[t]])
assert np.isclose(avg,params['total'])
print(output)