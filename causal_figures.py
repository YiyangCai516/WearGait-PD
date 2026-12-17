"""Regenerate the figures and table cells from aggregate data only."""
from pathlib import Path
import argparse
import limits
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
ink, blue, teal, rust = '#172F44', '#245699', '#00776D', '#B84818'
grid, grey, amber = '#D8E1E7', '#536879', '#946112'
plt.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':8.6, 'pdf.fonttype':42,
    'axes.spines.right':False, 'axes.spines.top':False, 'axes.linewidth':.65,
    'axes.edgecolor':grey, 'text.color':ink, 'axes.labelcolor':ink,
    'xtick.color':ink, 'ytick.color':ink, 'xtick.major.size':2.6,
    'ytick.major.size':2.6, 'xtick.labelsize':8, 'ytick.labelsize':8,
    'axes.axisbelow':True, 'lines.solid_capstyle':'round'
})


def save(fig, n):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Figure_{n}.{ext}', dpi=600,
                    metadata={'CreationDate':None, 'ModDate':None} if ext=='pdf' else {})
    plt.close(fig)


def heading(fig, x, y, name, title):
    fig.text(x,y,name,weight='bold',size=11.8,va='center')
    fig.text(x+.037,y,title,weight='bold',size=9.9,va='center')


def timing(d):
    fig = plt.figure(figsize=(7.2,5.18))
    heading(fig,.008,.962,'A','Which samples enter the last derivative?')
    a = fig.add_axes([.24,.68,.565,.186])
    a.set(xlim=(-11.55,2.55),ylim=(-.54,3.54),yticks=[])
    a.spines['left'].set_visible(False)
    a.set_xticks([-11,-9,-7,-5,-3,-1,0,1,2],[str(10*j).replace('-','−') for j in [-11,-9,-7,-5,-3,-1,0,1,2]])
    a.set_xlabel('Time relative to the jerk mark (ms)',labelpad=3)
    a.axvspan(-.5,2.5,color='#FCEAE2',lw=0)
    a.axvspan(-3.5,-.5,color='#E9F2F1',lw=0)
    a.text(-6,3.86,'Before the mark',ha='center',size=8.2,color=grey)
    a.text(1,3.86,'≥ 0 ms',ha='center',size=8.2,color=rust,weight='bold')
    a.text(3.02,3.86,'Last sample',size=8.2,weight='bold')
    for j in range(-11,3):
        a.axvline(j,color='#CEDAE1',lw=.5,zorder=0)
    a.axvline(-.5,color=rust,lw=.9,ls=(0,(3,2)))
    for y,lo,label,col,mark in [
        (3,-3,'Reference jerk',grey,'D'),(2,-4,'Centred, 0 ms',blue,'o'),
        (1,-6,'Trailing, 0 ms',teal,'s'),(0,-11,'Trailing, 50 ms',teal,'s')]:
        a.text(-17.35,y,label,color=col,va='center',weight='bold',size=8.7)
        a.plot([lo,lo+5],[y,y],color=col,lw=1.6)
        for j in range(lo,lo+6):
            face = rust if y==2 and j>=0 else col
            a.plot(j,y,marker=mark,ms=6.3,mec='white',mew=.65,mfc=face)
        a.text(3.02,y,f'{(lo+5)*10:+d} ms'.replace('-','−'),color=rust if y==2 else col,
               weight='bold',va='center',size=8.7)
    fig.add_artist(Line2D([.012,.989],[.555,.555],transform=fig.transFigure,color=grid,lw=.85))
    heading(fig,.008,.507,'B','Matched classification')
    heading(fig,.514,.507,'C','Loss relative to centred, 0 ms')
    b=fig.add_axes([.237,.102,.235,.332])
    c=fig.add_axes([.548,.102,.256,.332])
    specs=[('adjacent','Centred',blue,'o'),('prefix','Prefix',amber,'D'),
           ('causal0','Trailing',teal,'s'),('50ms','Centred',blue,'o'),
           ('causal50','Trailing',teal,'s'),('500ms','Centred',blue,'o'),
           ('causal500','Trailing',teal,'s')]
    for ax in (b,c):
        ax.set(ylim=(-.55,6.55),yticks=[])
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',color=grid,lw=.55)
        ax.axhspan(1.5,3.5,color='#F1F5F8',zorder=-2,lw=0)
    for y,label in [(5,'0 ms'),(2.5,'50 ms'),(.5,'500 ms')]:
        b.text(-.96,y,label,transform=b.get_yaxis_transform(),va='center',weight='bold',size=8.2)
    b.set(xlim=(.585,.905),xticks=[.6,.7,.8,.9],xlabel='Mean macro F1')
    c.set(xlim=(-.005,.26),xticks=[0,.05,.10,.15,.20,.25],xlabel='Decrease in pooled macro F1')
    c.axvline(0,lw=.9,color=grey)
    c.text(1.045,6.92,'Loss (95% CI)',transform=c.get_yaxis_transform(),size=8,weight='bold')
    for i,(key,text,col,shape) in enumerate(specs):
        y=6-i
        r=d.loc[key]
        b.text(-.065,y,text,color=col,ha='right',va='center',transform=b.get_yaxis_transform(),size=8.4)
        b.errorbar(r['mean'],y,xerr=r['sd'],fmt=shape,ms=4.2,color=col,capsize=3,lw=1.1)
        b.text(r['mean']+.021,y,f"{r['mean']:.3f}",color=col,va='center',size=8.1)
        if i:
            c.errorbar(r['drop'],y,xerr=[[r['drop']-r.lo],[r.hi-r['drop']]],
                       fmt=shape,color=col,ms=4.2,capsize=3,lw=1.15)
            s=f"{r['drop']:.3f} ({r.lo:.3f}–{r.hi:.3f})"
        else:
            s='Reference'
        c.text(1.045,y,s,va='center',transform=c.get_yaxis_transform(),size=7.6,color=ink)
    save(fig,1)


def forecasts(reg, strata):
    fig=plt.figure(figsize=(7.2,5.64))
    g=reg.query("source=='lb' and coverage=='all' and features=='sg' and split=='grouped'")
    for j,(target,name,col,marker) in enumerate([('mark','Jerk mark',blue,'o'),('stagger','Stagger onset',teal,'s')]):
        sub=g[g.target==target].sort_values('gap_ms')
        assert list(sub.gap_ms)==[50,100,250,500,1000,2000]
        x=np.log2(sub.gap_ms.to_numpy()/50)
        left=.083+.5*j
        heading(fig,.006+.5*j,.961,'AB'[j],name+'   ·   Average precision')
        heading(fig,.006+.5*j,.65,'CD'[j],name+'   ·   Recall')
        a=fig.add_axes([left,.712,.395,.199])
        b=fig.add_axes([left,.389,.395,.205])
        ap,pr,rec,lo,hi=[100*sub[k].to_numpy() for k in ['ap','prevalence','recall','recall_low','recall_high']]
        a.set_ylim(0,14 if not j else 1.4)
        a.set_yticks([0,4,8,12] if not j else [0,.4,.8,1.2])
        a.plot(x,pr,color=grey,ls=(0,(4,2.5)),lw=1.15)
        a.text(x[-1],pr[-1]+(.42 if not j else .045),'Prevalence',ha='right',size=7.9,color=grey)
        b.set(ylim=(0,9.7),yticks=[0,2,4,6,8])
        b.fill_between(x,lo,hi,color=col,alpha=.15,lw=0)
        b.vlines(x,lo,hi,color=col,linewidth=.85)
        for ax,vals in ((a,ap),(b,rec)):
            ax.set(xlim=(-.24,5.58),ylabel='%')
            ax.set_xticks(x,sub.gap_ms.astype(str))
            ax.plot(x,vals,marker=marker,ms=5.6,mew=.8,mec='white',color=col,lw=1.65)
            ax.grid(axis='y',color=grid,lw=.6)
            for k,align in ((0,'left'),(-1,'right')):
                label=f'{vals[k]:.2f}' if ax is a else f'{vals[k]:.1f}'
                ax.annotate(label,(x[k],vals[k] if ax is a else hi[k]),xytext=(0,9 if ax is a and j and k==-1 else (9 if ax is b and j and k==-1 else 4)),
                            textcoords='offset points',ha=align,color=col,weight='bold',size=8.3)
        a.tick_params(labelbottom=False)
        b.set_xlabel('Nominal gap (ms)',labelpad=2)
    heading(fig,.006,.268,'E','Stagger false positives per minute by task at 50 ms')
    names={'tandemgait':'Tandem gait','balance':'Balance','selfpace':'Self-paced',
           'hurriedpace_mat':'Hurried, mat','selfpace_mat':'Self-paced, mat',
           'selfpace_matturn':'Mat with turn','tug':'Timed Up and Go','hurriedpace':'Hurried'}
    tasks=strata.query("source=='lb' and target=='stagger' and features=='sg' and coverage=='all' and gap_ms==50 and group=='task'").sort_values('fp_min',ascending=False)
    assert set(tasks.value)==set(names) and len(tasks)==8
    for j in range(2):
        a=fig.add_axes([.178+j*.50,.058,.299,.16])
        a.set(xlim=(0,4.93),ylim=(-.55,3.55),yticks=[],xticks=range(5))
        a.spines['left'].set_visible(False)
        a.grid(axis='x',color=grid,lw=.6)
        a.axvline(1,color=rust,ls=(0,(3,2)),lw=1)
        for i,r in enumerate(tasks.iloc[4*j:4*j+4].itertuples()):
            col=rust if r.fp_min>1 else teal
            a.text(-.1,3-i,names[r.value],ha='right',va='center',size=8.1)
            a.barh(3-i,r.fp_min,color=col,height=.44)
            a.text(4.16 if r.fp_min>1 else 1.14,3-i,f'{r.fp_min:.2f}',va='center',size=8.1,color=col,weight='bold')
    save(fig,2)

def tables(reg):
    a=reg.query("source=='lb' and gap_ms==50")
    first=a.query("coverage=='all' and features=='sg'").set_index(['target','split'])
    second=a.query("coverage=='aligned' and split=='grouped'").set_index(['target','features'])
    rows=[]
    for target,label in [('mark','Jerk'),('stagger','Stagger')]:
        for key,place in [('grouped','Grouped'),('Hopkins_to_Seattle','To Seattle'),('Seattle_to_Hopkins','To Hopkins')]:
            r=first.loc[(target,key)]
            assert round(r.recall,8)==round(r.tp/r.positive,8)
            rows.append([label,place,f'{int(r.tp)} / {int(r.positive):,}',f'{r.ap:.4f}',
                         f'{100*r.recall:.1f}',f'{100*r.precision:.1f}' if r.tp+r.fp else '—',f'{r.fp_min:.2f}'])
    pd.DataFrame(rows,columns=['Outcome','Test design','Hits / positive','AP','Recall (%)','Precision (%)','FP/min']).to_csv(OUT/'Table_1.csv',index=False)
    rows=[]
    for key,name in [('sg','Lower back'),('chest','Chest'),('both','Both')]:
        row=[name]
        for target in ['mark','stagger']:
            r=second.loc[(target,key)]
            assert int(r.windows)==151536
            row.extend([f'{r.ap:.4f}',f'{100*r.recall:.1f}',f'{r.fp_min:.2f}'])
        rows.append(row)
    cols=['Input']+[t+' '+m for t in ['Jerk','Stagger'] for m in ['AP','recall (%)','FP/min']]
    pd.DataFrame(rows,columns=cols).to_csv(OUT/'Table_2.csv',index=False)


if __name__=='__main__':
    guard=limits.claim()
    parser=argparse.ArgumentParser()
    parser.add_argument('--recomputed',action='store_true',help='Read freshly computed tables from analysis/tables')
    args=parser.parse_args()
    folder=OUT/'tables' if args.recomputed else ROOT/'results'
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(folder/'matched.csv').set_index('model')
    reg=pd.read_csv(folder/'regular.csv')
    strata=pd.read_csv(folder/'strata.csv')
    assert (d.n==19450).all()
    tables(reg)
    timing(d)
    forecasts(reg,strata)

