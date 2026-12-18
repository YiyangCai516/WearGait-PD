"""Compare filters on matched windows and build features for regular forecasts."""
import limits
if __name__=='__main__': _guard=limits.claim()
from causal_signals import *
from evaluate import rf,f1_score
from sklearn.metrics import average_precision_score
gaps=np.array([5,10,25,50,100,200])
filters=['sg','butter','ema','raw']
def matched():
 old=pd.read_csv(base/'full/matched_oof.csv')
 a=merge('sg');d=order('full')
 assert np.array_equal(d.pid.to_numpy()[a['r']],old.pid) and np.array_equal(old.y,a['y'])
 grid=pd.read_csv(base/'full/grid_oof.csv')
 assert np.array_equal(d.pid.to_numpy()[a['gr']],grid.pid) and np.array_equal(grid.y,a['gy'])
 y=a['y'];fold=old.fold.to_numpy();pid=old.pid.to_numpy()
 idx=np.random.default_rng(20261218).integers(0,len(set(pid)),size=(5000,len(set(pid))))
 def boot(q):
  s=np.unique(pid,return_inverse=True)[1]
  z=np.bincount(4*s+2*y+q.astype(int),minlength=4*len(set(pid))).reshape(-1,4)
  tn,fp,fn,tp=z[idx].sum(1).T
  return tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)
 rows=[]
 for name in ['adjacent','prefix','50ms','500ms','causal0','causal50','causal500']:
  if name.startswith('causal'):
   i=['causal0','causal50','causal500'].index(name)
   p=np.full(len(y),np.nan)
   for j in range(5):
    test=fold==j
    assert set(pid[test]).isdisjoint(pid[~test])
    p[test]=rf(a['X'][~test,i],y[~test]).predict_proba(a['X'][test,i])[:,1]
   assert np.isfinite(p).all()
   old[name]=p
  q=old[name].to_numpy()>.5
  splits=[f1_score(y[fold==j],q[fold==j],average='macro') for j in range(5)]
  score=f1_score(y,q,average='macro');b=boot(q)
  if name=='adjacent':ref=score;b0=b
  lo,hi=np.quantile(b0-b,[.025,.975])
  rows.append(dict(model=name,n=len(y),positive=int(y.sum()),mean=np.mean(splits),sd=np.std(splits,ddof=1),pooled=score,drop=ref-score,lo=lo,hi=hi,**{f'fold{j}':s for j,s in enumerate(splits)}))
  log(name,round(np.mean(splits),5))
 old.to_csv(dt/'matched_oof.csv',index=False)
 pd.DataFrame(rows).to_csv(pub/'matched.csv',index=False)
def compact(v,jj,k):
 # Independent of task, event labels, site, and record length.
 sm=filt(v,k);m=jerk(sm)
 b=np.lib.stride_tricks.sliding_window_view(m,100)[jj]
 u=np.lib.stride_tricks.sliding_window_view(sm,100,axis=0)[jj]
 def norm(x):return np.linalg.norm(x,axis=1)
 vals=[b.mean(1),b.std(1),b.max(1),b.min(1),b[:,-25:].mean(1),b[:,-10:].mean(1),b[:,-5:].max(1),b[:,-1],norm(u.std(2)),norm(np.ptp(u,axis=2)),norm(u[:,:,-10:].mean(2)-u[:,:,:10].mean(2)),norm(u[:,:,-10:].std(2))]
 out=np.column_stack(vals).astype('f')
 assert np.isfinite(out).all()
 return out
def target(hit,jj):
 timeline=np.r_[0,np.cumsum(hit,dtype=int)]
 first=jj[:,None]+100+gaps
 end=first+50
 return np.where(end<=len(hit),timeline[end.clip(max=len(hit))]-timeline[first.clip(max=len(hit))],-1).astype('i1')
def grids():
 # Primary lead is 50 ms before a 0.5 s target bin. Secondary lead values fixed in advance.
 d=order('full');ch=order('xiphoid')
 m=ch.set_index('id');all_lb=set(d.id)
 for kind,dd in [('lb',d),('chestextra',ch[~ch.id.isin(all_lb)])]:
  path=dt/(kind+'.npz')
  if path.exists():continue
  rows=[]
  for r in dd.itertuples():
   v,x,c=load('full' if kind=='lb' else 'xiphoid',r.id)
   jj=np.arange(50,len(v)-154,50)
   if not len(jj):continue
   if len(rows)<3:
    for k in filters:
     past=compact(v[:jj[0]+100],jj[:1],k)
     assert np.allclose(past,compact(v,jj,k)[:1],atol=1e-6)
   onset=(c==1)&np.r_[False,c[:-1]!=1]
   recent=np.lib.stride_tricks.sliding_window_view(c==1,100)[jj].any(1)
   out=dict(rec=np.repeat(r.id,len(jj)),t=jj+100,mark=target(x[:,2],jj),stagger=target(onset,jj),recent=recent)
   if kind=='lb':
    for k in filters:out[k]=compact(v,jj,k)
    chest=np.full((len(jj),12),np.nan,'f')
    if r.id in m.index and r.trimmed==0 and m.loc[r.id,'trimmed']==0:
     cv,cx,cc=load('xiphoid',r.id)
     assert len(cv)==len(v) and np.array_equal(c,cc)
     chest=compact(cv,jj,'sg')
    out['chest']=chest
   else:out['chest']=compact(v,jj,'sg')
   rows.append(out)
   if len(rows)%250==0:log('grid',kind,len(rows))
  result={k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
  if kind=='lb':
   g=pd.read_csv(base/'full/grid_oof.csv')
   assert np.array_equal(g.y,result['mark'][:,0])
   assert np.array_equal(g.pid,d.set_index('id').loc[result['rec'],'pid'])
  save(path,**result)
  log('saved',kind,len(rows),len(result['t']))
 # Complete chest cohort, including chest records with different trim.
 with np.load(dt/'lb.npz') as a,np.load(dt/'chestextra.npz') as b:
  ok=np.isfinite(a['chest']).all(1)
  tables=[{k:z[k][w] for k in ['rec','t','stagger','recent','chest']} for z,w in [(a,ok),(b,slice(None))]]
  ids=set(tables[0]['rec'])|set(tables[1]['rec'])
  for r in ch[~ch.id.isin(ids)].itertuples():
   v,x,c=load('xiphoid',r.id);jj=np.arange(50,len(v)-154,50)
   if not len(jj):continue
   onset=(c==1)&np.r_[False,c[:-1]!=1]
   tables.append(dict(rec=np.repeat(r.id,len(jj)),t=jj+100,stagger=target(onset,jj),recent=np.lib.stride_tricks.sliding_window_view(c==1,100)[jj].any(1),chest=compact(v,jj,'sg')))
  allch={k:np.concatenate([z[k] for z in tables]) for k in tables[0]}
  assert len(allch['rec'])==155450 and len(set(allch['rec']))==1460
  save(dt/'chest.npz',**allch)
 log('PASS: all time grids and synchronised clinical arrays')
if __name__=='__main__':
 setup()
 if not (pub/'matched.csv').exists():matched()
 grids()
