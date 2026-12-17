"""WearGait-PD prospective timing audit. Run from the WearGait-PD code folder."""
import limits
if __name__=='__main__': _guard=limits.claim()
from prepare import base,np,pd,meta,sys,entr
import os,time,psutil
from scipy.signal import lfilter,savgol_coeffs,sosfilt,sosfilt_zi,butter
from evaluate import starts,features
from threadpoolctl import threadpool_limits
root=base/'analysis'
dt=root/'local';dt.mkdir(parents=True,exist_ok=True)
pub=root/'tables';pub.mkdir(exist_ok=True)
def setup():
 if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 threadpool_limits(1)
def log(*a):
 print(time.strftime('%H:%M:%S'),*a,flush=True)
def save(p,**kw):
 with p.with_suffix('.part').open('wb') as f:np.savez(f,**kw)
 p.with_suffix('.part').replace(p)
def order(dr):
 d=pd.read_csv(base/dr/'record_qc.csv').query('status=="ok"').copy()
 d['filename']=d.id.map(meta().set_index('id').name)
 return d.sort_values('filename',key=lambda s:s.str.lower()).reset_index(drop=True)
def load(dr,key):
 with np.load(base/dr/'cache'/(key+'.npz')) as f:return tuple(f[n] for n in ['raw','series','clinical'])
def filt(v,k):
 if k=='sg':
  w=savgol_coeffs(5,2,pos=4,use='conv')
  return lfilter(w,[1.],np.pad(v,((4,0),(0,0)),mode='edge'),axis=0)[4:]
 if k=='butter':
  b=butter(2,10,fs=100,output='sos')
  return sosfilt(b,v,axis=0,zi=sosfilt_zi(b)[:,:,None]*v[0])[0]
 if k=='ema':return lfilter([.3],[1.,-.7],v,axis=0,zi=.7*v[:1])[0]
 if k=='raw':return v
 raise ValueError(k)
def jerk(sm):return np.r_[0.,np.sqrt(np.sum((np.diff(sm,axis=0).T/.01)**2,axis=0))]
def transform(sm):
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

def getfeatures(zh,ix):
 win=zh[ix[:,None]+np.arange(100)]
 return features(win[:,:,0],win[:,:,1])
def check(raw):
 for k in ['sg','butter','ema','raw']:
  x=filt(raw,k)
  for e in [173,601,len(raw)//2]:
   short=filt(raw[:e],k)
   changed=raw.copy();changed[e:]=12345
   assert np.allclose(x[:e],short,rtol=0,atol=1e-11)
   assert np.allclose(x[:e],filt(changed,k)[:e],rtol=0,atol=1e-11)
   if k=='sg':
    z=np.column_stack(transform(x[:e+20]))[:e]
    y=np.column_stack(transform(short))
    assert np.allclose(z,y,equal_nan=True,rtol=0,atol=1e-8)
 log('PASS: four filters, three cutoffs, prefix and perturbed suffix. SG trailing features identical.')
def process():
 d=order('full')
 check(load('full',d.id.iloc[0])[0])
 s=time.monotonic()
 for start in range(0,len(d),100):
  dest=dt/f'sg_{start:04}.npz'
  if dest.exists():continue
  seq=[];truth=[];rec=[];gr=[];gridlabels=[];gridrec=[]
  for r in d.iloc[start:start+100].itertuples():
   v,x,c=load('full',r.id)
   sm=filt(v,'sg')
   zh=np.column_stack(transform(sm)).astype('f')
   pairs=[(j,y) for j,y in starts(x,0) if j>=74]
   if pairs:
    j,y=map(np.array,zip(*pairs))
    a=np.stack([getfeatures(zh,j-gap) for gap in [0,5,50]],axis=1)
    assert np.isfinite(a).all()
    seq.append(a);truth.extend(y);rec.extend([r.Index]*len(j))
   jj=np.arange(50,len(x)-154,50)
   assert len(jj)>0
   gr.append(getfeatures(zh,jj));gridlabels.extend(x[jj[:,None]+np.arange(105,155),2].max(1));gridrec.extend([r.Index]*len(jj))
  save(dest,X=np.concatenate(seq),y=np.array(truth,'i1'),r=np.array(rec,'i2'),gx=np.concatenate(gr),gy=np.array(gridlabels,'i1'),gr=np.array(gridrec,'i2'))
  log('SG records',min(start+100,len(d)),'elapsed',round(time.monotonic()-s,1))
 data=merge('sg')
 for g,fn in [('','matched'),('g','grid')]:
  old=pd.read_csv(base/'full'/(fn+'_oof.csv'))
  assert np.array_equal(d.pid.to_numpy()[data[g+'r']],old.pid)
  assert np.array_equal(data[g+'y'],old.y)
  assert np.isfinite(data[g+'x' if g else 'X']).all()
 log('PASS: all matched and regular windows aligned to v3.')
def merge(prefix):
 a={}
 for f in sorted(dt.glob(prefix+'_*.npz')):
  with np.load(f) as z:
   for k in z.files:a.setdefault(k,[]).append(z[k])
 return {k:np.concatenate(v) for k,v in a.items()}
if __name__=='__main__':
 setup()
 process()

