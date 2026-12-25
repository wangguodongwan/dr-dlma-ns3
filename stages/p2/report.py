"""Figures 9 and 10. Plot actual AP receptions, never duplicated delayed ACKs."""
import numpy as np
import torch
from audit import audit,metrics,smooth,figure,OUT,W,N,write_rows,theory
from dynamic import tasks,dynamic


def report():
    torch.set_num_threads(1)
    plots={}
    all_rows=[]
    segments=[]
    times=[]
    for task in tasks():
        row,ok,mask=audit(task)
        data=metrics(row,ok)
        all_rows.append(data)
        ident=(data['variant'],row['name'],data['mechanism'])
        plots[ident]=row,smooth(ok),data
        starts=[s['start'] for s in row['epochs']]+[N]
        for j,e in enumerate(row['epochs']):
            lo,hi=starts[j:j+2]
            events=[(t,k) for t,k,*_ in row['agents_info'][0]['events'] if lo<=t<hi]
            segments.append(dict(scenario=row['name'],variant=ident[0],mechanism=ident[2],
                 start=lo,end_exclusive=hi,theory=theory(e),last_window=ok[hi-W:hi].mean(),
                 segment_mean=ok[lo:hi].mean(),events=' '.join(f'{k}@{t}' for t,k in events),
                 beacons=' '.join(f'{a//2}->{b//2}@{t}' for t,i,a,b,_ in row['beacons'] if lo<=t<hi)))
    write_rows(OUT/'dynamic.csv',all_rows)
    write_rows(OUT/'segments.csv',segments)
    plt=figure()
    x=np.arange(N)
    names=list(dynamic())
    titles=['Node movement','AP movement','Schedule changes','Departure and arrival']
    for variant in ('strict','onehot'):
        fig,axes=plt.subplots(2,2,figsize=(12.5,7.6))
        fig.subplots_adjust(left=.075,right=.975,bottom=.11,top=.81,hspace=.42,wspace=.19)
        fig.text(.055,.935,'Fig. 9    |    Tracking changes in a slotted acoustic network',weight='bold',size=18)
        mode='strict-paper' if variant=='strict' else 'improved / one-hot'
        for ax,name,title in zip(axes.flat,names,titles):
            row,y,a=plots[variant,name,'nimble']
            _,z,b=plots[variant,name,'continuous']
            timing=dict(scenario=name,mode=a['mode'],variant=variant)
            for key in ('updates','seconds','cpu'):
                timing['nimble_'+key]=a[key]
                timing['continuous_'+key]=b[key]
                timing['saved_'+key]=1-a[key]/b[key]
            times.append(timing)
            theory_line=np.zeros(N)
            for e in row['epochs']:
                theory_line[e['start']:]=theory(e)
                if e['start']:
                    ax.axvline(e['start'],ls=':',lw=1,color='#637786')
            resumes=[t for t,k,*_ in row['agents_info'][0]['events'] if k=='resume']
            ax.plot(x[::25],z[::25],color='#96a9bb',lw=1.3,label='Continuous')
            ax.plot(x[::25],y[::25],color='#00796b',lw=1.6,label='Nimble')
            ax.plot(x,theory_line,color='#ce5a28',ls='--',lw=1.25,label='Theory')
            ax.scatter(resumes,y[resumes],color='#6d419a',s=22,marker='D',label='Resume',zorder=5)
            ax.set(title=f'{name}   {title}',ylim=(0,1.07),xlim=(0,N),ylabel='Packets / slot',xlabel='Slot')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',ncol=4,frameon=False,bbox_to_anchor=(.045,.91))
        fig.text(.055,.022,mode+'    /    seed 42    /    AP throughput over trailing 2,000 slots    /    dotted lines mark environmental changes')
        fig.savefig(OUT/f'fig9-{variant}.png',dpi=145)
        plt.close(fig)
    write_rows(OUT/'fig10.csv',times)
    fig,axes=plt.subplots(2,2,figsize=(12,7.7))
    fig.subplots_adjust(top=.81,left=.08,right=.98,bottom=.11,hspace=.45,wspace=.23)
    fig.text(.045,.935,'Fig. 10    |    Training cost and elapsed time',size=18,weight='bold')
    for axrow,variant,mode in zip(axes,('strict','onehot'),('strict-paper','improved / one-hot')):
        entries=[r for r in times if r['variant']==variant]
        for ax,key,title,target in zip(axrow,('updates','seconds'),('Updates (energy units)','Wall time (s)'),(.74,.57)):
            u=np.arange(4)
            for mech,offset,color in [('continuous',-.18,'#9aafc4'),('nimble',.18,'#00796b')]:
                vals=[r[mech+'_'+key] for r in entries]
                ax.bar(u+offset,vals,.34,label=mech.title(),color=color)
            for i,r in enumerate(entries):
                ax.text(i,r['continuous_'+key]*1.04,f"{r['saved_'+key]:.1%}",ha='center')
            ax.set_xticks(u,names)
            ax.set_ylim(0,ax.get_ylim()[1]*1.14)
            ax.set_title(mode+'    |    '+title,pad=9)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',ncol=2,bbox_to_anchor=(.04,.91),frameon=False)
    fig.text(.045,.03,'Labels show savings relative to continuous training. Paper reports >74% fewer updates and >57% less time. One paired run per setting.')
    fig.savefig(OUT/'fig10.png',dpi=145)
    plt.close(fig)
    print('Passed Fig. 9/10:',len(all_rows),'runs;',N*len(all_rows),'AP slots and local feedback checks')
    for r in times:
        print(r['variant'],r['scenario'],round(r['saved_updates'],4),round(r['saved_seconds'],4))


if __name__=='__main__':
    report()