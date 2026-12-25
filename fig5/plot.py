"""Plot audited, measured Fig. 5 results. Run on Windows with Matplotlib and Microsoft YaHei."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
fonts={f.name for f in fm.fontManager.ttflist}
family=next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei','PingFang SC'] if n in fonts),None)
if not family:
    raise RuntimeError('Please run plot.py with a Chinese font (Microsoft YaHei or Noto Sans CJK SC).')
ink='#142D43'
muted='#455E71'
teal='#006F80'
red='#BF4C20'
grid='#DDE5E9'
plt.rcParams.update({'font.family':family, 'axes.unicode_minus':False,'font.size':11,
    'text.color':ink, 'axes.labelcolor':muted, 'xtick.color':muted, 'ytick.color':muted,
    'axes.edgecolor':grid,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False, 'xtick.major.size':0, 'ytick.major.size':0,
    'axes.titlelocation':'left', 'axes.titleweight':'bold','axes.titlepad':13,
    'axes.labelpad':8, 'axes.titlesize':14,'svg.fonttype':'path','svg.hashsalt':'fig5-dr-dlma'})

def read():
    with (OUT/'comparison.csv').open() as f:
        data=[{k:(float(v) if k!='panel' else v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(data)==32
    return {p:[r for r in data if r['panel']==p] for p in ['a','b','c1','c2']}

labels={
 'a':('5(a)   TDMA 共存','TDMA 每 10 个时隙占用数 X'),
 'b':('5(b)   ALOHA 共存','ALOHA 发送概率 q'),
 'c1':('5(c) 上   混合接入，固定 X = 2','ALOHA 发送概率 q'),
 'c2':('5(c) 下   混合接入，固定 q = 0.1','TDMA 每 10 个时隙占用数 X')}
def ticks(panel,rows):
    return [str(int(r['x'])) if panel in ('a','c2') else f"{r['q']:.1f}" for r in rows]

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=165,facecolor='white')
    fig.savefig(OUT/(name+'.svg'),facecolor='white')
    plt.close(fig)

def comparison(groups):
    fig,axes=plt.subplots(2,2,figsize=(14.5,10))
    fig.subplots_adjust(left=.085,right=.97,top=.813,bottom=.128,hspace=.50,wspace=.245)
    fig.text(.045,.95,'DR-DLMA  |  Fig. 5  网络总吞吐量对比',fontsize=21,weight='bold')
    fig.text(.045,.91,'ns-3.38  /  Aqua-Sim-TG 传播时延     ·     每点 5 个种子，每次 50,000 个时隙     ·     统计最后 2,000 个时隙',fontsize=11.5,color=muted)
    key=[Line2D([],[],lw=2.5,color=teal,marker='o',label='复现均值'),
         Line2D([],[],lw=0,marker='|',color=teal,markersize=14,markeredgewidth=2,label='误差棒为 ±1 个样本标准差'),
         Line2D([],[],lw=1.4,marker='D',ms=7,mfc='white',color=red,label='论文 Total（图中读数）'),
         Line2D([],[],ls='--',lw=1.5,color=ink,label='按论文第 5 节公式计算的最优期望')]
    fig.legend(handles=key,loc='center left',bbox_to_anchor=(.037,.872),ncol=4,frameon=False,columnspacing=2.2)
    for ax,(panel,rows) in zip(axes.flat,groups.items()):
        x=np.arange(len(rows))
        a,b,s,t=([r[key] for r in rows] for key in ('paper_total','mean','sd','theory'))
        ax.set_title(labels[panel][0])
        ax.set_xticks(x,ticks(panel,rows))
        ax.set_xlabel(labels[panel][1])
        ax.set_ylabel('成功包数 / 时隙')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=grid,lw=.85)
        ax.set_xlim(-.32,len(x)-.68)
        ylo=min(np.array(b)-s)
        yhi=max(np.array(b)+s)
        if panel=='a':
            ax.set_ylim(min(.84,ylo-.02),max(1.04,yhi+.01))
        elif panel=='c2':
            ax.set_ylim(min(.72,ylo-.02),max(.94,yhi+.01))
        else:
            ax.set_ylim(min(.395,ylo-.02),1.05)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.plot(x,a,lw=1.6,color=red,marker='D',ms=8,mfc='white',mew=1.4,zorder=3)
        ax.plot(x,t,color=ink,ls=(0,(4,3)),lw=1.5,zorder=4)
        ax.errorbar(x,b,yerr=s,fmt='o-',ms=5.4,lw=2,color=teal,elinewidth=1.4,capsize=4,capthick=1.4,zorder=5)
        mae=np.mean(np.abs(np.subtract(b,t)))
        ax.text(.99,1.056,f'对理论值 MAE  {mae:.4f}',ha='right',va='bottom',transform=ax.transAxes,fontsize=10,color=muted)
        if panel=='c1':
            for i in [3,4]:
                ax.annotate(f'{t[i]:.2f}',(i,t[i]),xytext=(0,-20),textcoords='offset points',
                            color=ink,ha='center',fontsize=10)
    fig.text(.045,.05,'注   各子图纵轴范围不同。图 5(c) 上图在 q = 0.7 和 0.9 时，论文图中读数为 0.70 和 0.90，表 2 对应 0.62 和 0.74。',fontsize=10.8,color=muted)
    fig.text(.045,.022,'MAE 为各参数点复现均值与公式最优期望的平均绝对差。论文读数从第 1633 页的矢量图提取，未获得作者原始样本。',fontsize=10.2,color=muted)
    save(fig,'fig5-comparison')

def seeds(groups):
    fig,axes=plt.subplots(2,2,figsize=(15,8.5),gridspec_kw={'width_ratios':[11,7]})
    fig.subplots_adjust(left=.08,right=.97,top=.79,bottom=.14,hspace=.52,wspace=.135)
    fig.text(.042,.94,'五次独立训练的末窗吞吐量',weight='bold',fontsize=21)
    fig.text(.042,.892,'格内为最后 2,000 个时隙的成功包数 / 时隙。颜色表示与公式最优期望的差值，越偏橙色表示低于期望越多。',fontsize=11.5,color=muted)
    cmap=LinearSegmentedColormap.from_list('gap',['#9A3310','#E38049','#FCE0BD','#F3F6F8','#CCE8EB','#85C6D0','#398092'])
    v=min(-.15,min(r['minimum']-r['theory'] for rows in groups.values() for r in rows))
    norm=TwoSlopeNorm(vmin=np.floor(v*20)/20,vcenter=0,vmax=.05)
    for ax,panel in zip(axes.flat,('a','c1','b','c2')):
        rows=groups[panel]
        numbers=np.array([[r[f'seed_{s}'] for r in rows] for s in range(42,47)])
        gap=numbers-np.array([r['theory'] for r in rows])
        im=ax.imshow(gap,aspect='auto',cmap=cmap,norm=norm)
        ax.set_title(labels[panel][0])
        ax.set_xticks(np.arange(len(rows)),ticks(panel,rows))
        ax.set_yticks(np.arange(5),list(range(42,47)))
        ax.set_xlabel(labels[panel][1])
        ax.set_ylabel('种子')
        ax.set_xticks(np.arange(.5,len(rows)-1),minor=True)
        ax.set_yticks(np.arange(.5,4),minor=True)
        ax.grid(which='minor',color='white',lw=2)
        ax.tick_params(which='minor',length=0)
        for (i,j),val in np.ndenumerate(numbers):
            tone=norm(gap[i,j])
            ax.text(j,i,f'{val:.4f}',ha='center',va='center',fontsize=10,
                    color='white' if tone<.14 or tone>.96 else ink)
    cax=fig.add_axes([.55,.94,.41,.018])
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[norm.vmin,-.1,-.05,0,.05])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9)
    fig.text(.043,.04,'同一随机种子在不同参数点复用随机流。单个窗口是有限样本，随机接入场景的实测值可能略高于理论期望。',color=muted)
    save(fig,'fig5-seeds')

if __name__=='__main__':
    groups=read()
    comparison(groups)
    seeds(groups)