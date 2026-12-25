"""Audit distributed simulations and plot theory independently of training."""
from audit import audit,metrics,figure,OUT,write_rows,theory,N,W,smooth
from static import tasks,DELAYS
import numpy as np
import torch
import sys


def report(which):
    torch.set_num_threads(1)
    rows=[]
    plots={}
    for task in tasks(which):
        row,ok,mask=audit(task)
        v=metrics(row,ok)
        end=mask[-W:]
        k=row['agents']
        contribution=[float(np.mean((end==1<<i)&ok[-W:])) for i in range(len(row['epochs'][0]['delays']))]
        assert np.isclose(sum(contribution),v['total'])
        v['abs_error_theory']=abs(v['theory']-v['total'])
        v['agents_total']=sum(contribution[:k])
        v['delays']=' '.join(map(str,row['epochs'][0]['delays']))
        for i,value in enumerate(contribution):
            v[f'node{i+1}']=value
        for i,value in enumerate(row['updates']):
            v[f'updates_agent{i+1}']=value
        rows.append(v)
        plots[row['name'],v['variant']]=(v,smooth(ok))
        print(which,v['scenario'],v['variant'],v['total'],v['theory'],v['updates'])
    write_rows(OUT/f'fig{which}.csv',rows)
    plt=figure()
    if which=='8':
        fig,axes=plt.subplots(1,2,figsize=(12,5.2))
        fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.2,wspace=.2)
        fig.text(.05,.906,'Fig. 8    |    Robustness to changes in propagation delay',size=17,weight='bold')
        for ax,panel,label in zip(axes,['8a','8b'],['Two TDMA nodes','Two ALOHA nodes']):
            x=np.arange(4)
            for name,offset,color in [('strict',-.25,'#839cb4'),('onehot',0,'#3177aa'),('period',.25,'#00796b')]:
                data=[plots[f'{panel}-{j}',name][0] for j in range(1,5)]
                ax.bar(x+offset,[v['total'] for v in data],.24,color=color,label={'strict':'strict-paper','onehot':'improved / one-hot','period':'improved / period'}[name])
            ax.axhline(data[0]['theory'],ls='--',color='#bf4b22',lw=1.6,label='Theory')
            ax.set_xticks(x,[' / '.join(map(str,d)) for d in DELAYS])
            ax.set(title=panel+'   '+label,ylim=(0,1.08 if panel=='8a' else .62),ylabel='Packets / slot',xlabel='One-way delays (slots)')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper left',ncol=4,bbox_to_anchor=(.04,.87),frameon=False)
        fig.text(.05,.035,'Last 2,000 slots of 50,000    /    seed 42    /    theory: 1.00 with TDMA, 0.54 with ALOHA    /    scales differ by panel')
    else:
        fig,(ax,bar)=plt.subplots(1,2,figsize=(12.2,5.3),gridspec_kw={'width_ratios':[1.7,1]})
        fig.subplots_adjust(left=.07,right=.98,top=.74,bottom=.18,wspace=.22)
        fig.text(.05,.916,'Fig. 6    |    Five independent agents with TDMA and ALOHA',size=17,weight='bold')
        for name,offset,color in [('strict',-.25,'#839cb4'),('onehot',0,'#3177aa'),('period',.25,'#00796b')]:
            v,y=plots['6',name]
            ax.plot(np.arange(N)[::25],y[::25],lw=1.5,color=color,label={'strict':'strict-paper','onehot':'improved / one-hot','period':'improved / period'}[name])
            bar.bar(np.arange(5)+offset,[v[f'node{i+1}'] for i in range(5)],.24,color=color)
        ax.axhline(v['theory'],ls='--',lw=1.5,color='#bf4b22',label='Theory (0.48)')
        ax.set(title='Aggregate AP throughput',xlabel='Slot',ylabel='Packets / slot',xlim=(0,N),ylim=(0,.6))
        bar.set_xticks(range(5),[f'DR {i+1}' for i in range(5)])
        bar.set(title='Agent contributions, last 2,000 slots',ylabel='Packets / slot')
        fig.legend(*ax.get_legend_handles_labels(),loc='upper left',ncol=4,bbox_to_anchor=(.04,.875),frameon=False)
        fig.text(.05,.035,'Rolling window of 2,000 slots    /    seed 42    /    each agent uses its own observations, network, replay buffer and random stream')
    fig.savefig(OUT/f'fig{which}.png',dpi=145)
    print('Passed',len(rows),'models of the network,',N*len(rows),'AP slots,',N*len(rows)*k,'local feedback checks')


if __name__=='__main__':
    report(sys.argv[1])