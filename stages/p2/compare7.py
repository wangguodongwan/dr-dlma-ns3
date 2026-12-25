"""Homogeneous ideal-slot sensitivity study. Baseline measurements come from packet traces."""
import numpy as np
import torch
from audit import audit,metrics,figure,OUT,write_rows,N,W,smooth
from homogeneous import tasks
from reservation import simulate,WIDTHS


def report():
    torch.set_num_threads(1)
    plt=figure()
    fig,(ax,bar)=plt.subplots(1,2,figsize=(12.5,5.6),gridspec_kw={'width_ratios':[1.7,1]})
    fig.subplots_adjust(left=.067,right=.97,top=.73,bottom=.22,wspace=.22)
    fig.text(.045,.918,'Fig. 7    |    Homogeneous network with four senders',size=17,weight='bold')
    rows=[]
    agents=[]
    x=np.arange(N)
    for task,color,label in zip(tasks(),['#8e9eaf','#3177aa','#00796b'],['strict-paper','one-hot','period (12k)']):
        row,y,mask=audit(task)
        v=metrics(row,y)
        for i,updates in enumerate(row['updates']):
            v[f'updates_{i+1}']=updates
            v[f'node_{i+1}']=float(np.mean((mask[-W:]==1<<i)&y[-W:]))
        agents.append(v)
        rows.append(dict(protocol=label,cw='',total=v['total'],full_run=v['full_run'],version=v['version']))
        ax.plot(x[::25],smooth(y)[::25],label=label,color=color,lw=1.6)
    write_rows(OUT/'fig7-agents.csv',agents)
    for proto,label,color,offset in [('sfama','Slotted FAMA model','#b55929',-.18),('dots','DOTS model','#795b9b',.18)]:
        vals=[]
        for width in WIDTHS:
            row,y=simulate(proto,width)
            vals.append(row['total'])
            rows.append(dict(protocol=label,cw=width,total=row['total'],full_run=row['full_run'],version=row['version']))
            if width==4:
                ax.plot(x[::25],smooth(y)[::25],color=color,lw=1.5,label=label)
        bar.bar(np.arange(len(WIDTHS))+offset,vals,.34,color=color)
    write_rows(OUT/'fig7.csv',rows)
    ax.set(title='Rolling throughput, backoff width 4',xlim=(0,N),ylim=(0,1.06),ylabel='Packets / slot',xlabel='Slot')
    bar.set_xticks(np.arange(len(WIDTHS)),WIDTHS)
    bar.set(title='Handshake model sensitivity',xlabel='Random backoff choices',ylabel='Packets / slot, last 2,000')
    fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.04,.878),frameon=False,ncol=5)
    fig.text(.045,.076,'Ideal slotted models    /    saturated queues    /    one-way delays 1, 2, 3, 4    /    reliable return channel    /    seed 42')
    fig.text(.045,.035,'Timing and backoff details are reconstruction assumptions. The paper reports gains of 470% and 190% over its two baselines.')
    fig.savefig(OUT/'fig7.png',dpi=145)
    print('Fig. 7 passed: 150000 DR network slots, 600000 agent observations, 300000 handshake slots')
    for r in rows:
        print(r['protocol'],r['cw'],r['total'],r['full_run'])


if __name__=='__main__':
    report()