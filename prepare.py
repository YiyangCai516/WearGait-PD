"""Build local signal caches from approved, independently acquired V1 CSVs."""
import limits
from pathlib import Path
import os,tempfile
base=Path(__file__).resolve().parent
scratch=base/'work_temp'
scratch.mkdir(exist_ok=True)
for key in ('TMP','TEMP','TMPDIR','JOBLIB_TEMP_FOLDER'):
    os.environ[key]=str(scratch)
tempfile.tempdir=str(scratch)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,hashlib,re,argparse
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.special import entr
from joblib import Parallel,delayed
from functools import lru_cache
@lru_cache(maxsize=1)
def meta():
    records=[]
    for cohort,expected in (('PD',793),('Control',680)):
        files=sorted((base/'data'/cohort).glob('*.csv'),key=lambda p:p.name.lower())
        if len(files)!=expected:
            raise ValueError(f'Expected {expected} standard V1 files for {cohort}. See README.md.')
        for f in files:
            records.append(dict(name=f.name,cohort=cohort,id=f'rec{len(records):05d}'))
    a=pd.DataFrame(records)
    a['pid']=a.name.str.split('_').str[0].str.upper().str.removesuffix(' (CONTROL)')
    a['site']=a.pid.str.extract(r'([A-Z]+)')[0].map({'NLS':'JHOC','HC':'Bayview','WPD':'Seattle','WHC':'Seattle'})
    a['task']=a.name.str.split('_',n=1).str[1].str.lower().str[:-4]
    assert a.site.notna().all() and a.pid.nunique()==185 and not a.name.str.lower().duplicated().any()
    assert a.groupby('cohort').pid.nunique().to_dict()=={'PD':100,'Control':85}
    return a
def signal(v):
    sm=savgol_filter(v,5,2,axis=0,mode='interp')
    x=np.r_[0.,np.sqrt(np.sum((np.diff(sm,axis=0).T/.01)**2,axis=0))]
    z=np.zeros(len(x));h=np.full(len(x),np.nan)
    for i in range(49,min(499,len(x))):
        t=x[:i+1];m=np.median(t)
        z[i]=(x[i]-m)/(1.4826*np.median(abs(t-m))+1e-8)
    if len(x)>=500:
        batches=np.lib.stride_tricks.sliding_window_view(x,500)
        for j in range(0,len(batches),1024):
            t=batches[j:j+1024];m=np.median(t,axis=1)
            z[499+j:499+j+len(t)]=(t[:,-1]-m)/(1.4826*np.median(abs(t-m[:,None]),axis=1)+1e-8)
    for i in range(24,49):
        u=np.histogram(x[:i+1],bins=10)[0]+1.e-6
        h[i]=entr(u/u.sum()).sum()
    a=np.lib.stride_tricks.sliding_window_view(x,50)
    lo=a.min(1);rng=np.ptp(a,axis=1)
    bins=np.minimum(9,((a-lo[:,None])/np.where(rng==0,1,rng)[:,None]*10).astype(int))
    counts=np.bincount((bins+np.arange(len(a))[:,None]*10).ravel(),minlength=len(a)*10).reshape(-1,10)+1.e-6
    h[49:]=entr(counts/counts.sum(1)[:,None]).sum(1)
    return z,h
def mark(z):
    y=np.zeros(len(z),np.int8);last=-500
    for i in np.flatnonzero(z>10):
        if i-last>=500:y[i]=1;last=i
    return y
def process(row,f,cache,sensor="LowerBack"):
    pid=row.pid
    rec=dict(cohort=row.cohort,pid=pid,site=row.site,task=row.task,id=row.id,legacy=row.legacy)
    target=cache/(row.id+'.npz')
    if target.exists():
        with np.load(target,allow_pickle=False) as u:return dict(rec,**{k:u[k].item() for k in u.files if k not in ['raw','series','clinical']})
    axes=[sensor+'_Acc_'+c for c in 'XYZ'];gyr=['LowerBack_Gyr_'+c for c in 'XYZ']
    columns=axes+gyr+['ClinicalEvent']
    df=pd.read_csv(f,usecols=lambda x:x in columns,low_memory=False)
    if not set(axes)<=set(df.columns):return dict(rec,status='no_lower_back')
    raw=df[axes].to_numpy(float)
    finite=np.isfinite(raw).all(1)
    if finite.sum()<155:return dict(rec,status='insufficient_data')
    start,end=np.where(finite)[0][[0,-1]]
    if not finite[start:end+1].all():return dict(rec,status='internal_gap')
    raw=raw[start:end+1]
    if not np.ptp(raw,axis=0).any():return dict(rec,status='constant')
    z,h=signal(raw);y=mark(z)
    cl=df.ClinicalEvent.iloc[start:end+1].to_numpy() if 'ClinicalEvent' in df else np.full(len(y),'unknown')
    clinical=np.where(cl=='Stagger',1,np.where(cl=='FoG',2,0)).astype(np.int8)
    b=clinical==1
    regions=np.where(np.diff(np.r_[0,b,0]))[0].reshape(-1,2)
    series=np.column_stack([z,h,y]).astype(np.float32)
    stats=dict(status='ok',n=len(y),trimmed=len(df)-len(y),marks=int(y.sum()),stagger_samples=int(b.sum()),stagger_runs=len(regions),overlap=int(y[b].sum()),hit_runs=sum(int(y[i:j].any()) for i,j in regions),expected=y.sum()*b.mean(),fog_samples=int((clinical==2).sum()),has_annotation='ClinicalEvent' in df)
    with target.with_suffix('.tmp').open('wb') as stream:np.savez(stream,raw=raw,series=series,clinical=clinical,**stats)
    target.with_suffix('.tmp').replace(target)
    return dict(rec,**stats)

def run():
    a=meta().copy()
    a['legacy']=False
    for folder,sensor,n in [('full','LowerBack',1450),('xiphoid','Xiphoid',1460)]:
        out=base/folder
        cache=out/'cache';cache.mkdir(exist_ok=True,parents=True)
        records=[process(row,base/'data'/row.cohort/row.name,cache,sensor) for row in a.itertuples()]
        d=pd.DataFrame(records).sort_values(['pid','task'])
        if sensor=='Xiphoid':d.status=d.status.replace({'no_lower_back':'no_xiphoid'})
        d.to_csv(out/'record_qc.csv',index=False)
        assert (d.status=='ok').sum()==n
        print(folder,d.status.value_counts())
if __name__=='__main__':
    _slot=limits.claim()
    run()
