"""Held-out jerk classification. Test participants are shared by all methods, never by train and test."""
import limits
from prepare import base,meta,Parallel,delayed,np,pd,argparse,sys
from scipy.stats import entropy,skew,kurtosis
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
def starts(a,lead):
    # Replicate the reference sampling scheme using the unshifted labels.
    n=len(a)
    e=np.flatnonzero(a[:,2]==1)
    pos=e-100-lead
    pos=pos[pos>=0]
    if not len(pos):return []
    mask=np.zeros(n,bool)
    for t in e:mask[max(0,t-lead-150):min(n,t+50)]=True
    neg=[j for j in range(0,n-100,50) if not mask[j:j+100].any()]
    if len(neg)>2*len(pos):neg=np.array(neg)[np.linspace(0,len(neg)-1,2*len(pos),dtype=int)]
    return [(p,1) for p in pos]+[(p,0) for p in neg]
def features(x,h):
    return np.column_stack([x.mean(1),x.std(1),x.max(1),x.min(1),skew(x,axis=1),kurtosis(x,axis=1),entropy(abs(x)+1e-6,base=2,axis=1),h.mean(1)]).astype('float32')
def truncate_features(raw, end, original):
    # Refilter each prefix, keeping the original reference labels. Only the
    # last two differences can change for a centred five-point filter.
    a = raw[:end]
    smooth = savgol_filter(a,5,2,axis=0,mode='interp')
    m = np.r_[0.,np.linalg.norm(np.diff(smooth,axis=0)/.01,axis=1)]
    corrected = original.copy()
    for k in [-2,-1]:
        i = end+k
        v = m[max(0,i-499):i+1]
        med = np.median(v)
        corrected[k,0]=(m[i]-med)/(1.4826*np.median(abs(v-med))+1e-8)
        corrected[k,1]=entropy(np.histogram(m[i-49:i+1],bins=10)[0]+1e-6)
    return corrected

def rf(x,y):
    return RandomForestClassifier(n_estimators=100,random_state=42,class_weight='balanced',n_jobs=1).fit(x,y)
from sklearn.metrics import f1_score,average_precision_score,roc_auc_score
from sklearn.model_selection import GroupKFold

conditions=['adjacent','20ms','50ms','100ms','250ms','500ms','prefix']
def windows(out,r):
    target=out/'windows'/(r.id+'.npz')
    if target.exists():return
    with np.load(out/'cache'/(r.id+'.npz'),allow_pickle=False) as z:
        x=z['series'];raw=z['raw']
    wlist=[];labels=[]
    for j,y in starts(x,0):
        if j<50:continue
        ww=[x[j-g:j-g+100,:2] for g in (0,2,5,10,25,50)]
        if not np.isfinite(ww).all():continue
        ww.append(truncate_features(raw,j+100,ww[0]))
        wlist.append(ww);labels.append(y)
    if wlist:
        w=np.stack(wlist)
        X=np.stack([features(v[:,:,0],v[:,:,1]) for v in w.transpose(1,0,2,3)],axis=1)
        ok=np.isfinite(X).all(axis=(1,2))
        X=X[ok];y=np.array(labels)[ok]
    else:X=np.empty((0,7,8),np.float32);y=np.empty(0,int)
    jj=np.arange(50,len(x)-154,50,dtype=int)
    if len(jj):
        gy=x[jj[:,None]+np.arange(105,155),2].max(1).astype(int)
        w=x[jj[:,None]+np.arange(100),:2]
        gx=features(w[:,:,0],w[:,:,1])
        ok=np.isfinite(gx).all(1)
        gx=gx[ok];gy=gy[ok]
    else:gx=np.empty((0,8),np.float32);gy=np.empty(0,int)
    with target.with_suffix('.tmp').open('wb') as f:np.savez(f,X=X,y=y,gx=gx,gy=gy)
    target.with_suffix('.tmp').replace(target)

def fit(kind,fold,tr,te,X,y,grididx,gridX):
    m=rf(X[tr],y[tr])
    return (kind,fold,te,m.predict_proba(X[te])[:,1],grididx,m.predict_proba(gridX[grididx])[:,1] if kind=='50ms' else None)

def analyse():
    jobs=1
    out=base/'full'
    d=pd.read_csv(out/'record_qc.csv').query('status=="ok"').copy()
    assert len(d)==1450
    d['filename']=d.id.map(meta().set_index('id').name.str.lower())
    d=d.sort_values('filename')
    (out/'windows').mkdir(exist_ok=True)
    Parallel(n_jobs=limits.single_worker(jobs),verbose=5)(delayed(windows)(out,r) for r in d.itertuples())
    data=[];parts=[];gridparts=[]
    for r in d.itertuples():
        with np.load(out/'windows'/(r.id+'.npz')) as z:
            data.append(tuple(z[k] for k in ('X','y','gx','gy')))
            parts.extend([r.pid]*len(z['y']));gridparts.extend([r.pid]*len(z['gy']))
    X,y,gx,gy=[np.concatenate(x,axis=0) for x in zip(*data)]
    g=np.array(parts);gg=np.array(gridparts)
    assert np.isfinite(X).all() and np.isfinite(gx).all()
    print('Matched',X.shape,int(sum(y)),'grid',gx.shape,int(sum(gy)),flush=True)
    folds=list(GroupKFold(5).split(X,y,g))
    fp={s:i for i,(_,te) in enumerate(folds) for s in np.unique(g[te])}
    for j,s in enumerate(sorted(set(gg)-set(g))):fp[s]=j%5
    fold_g=np.array([fp[s] for s in gg]);fold_a=np.array([fp[s] for s in g])
    tasks=[]
    for i,(tr,te) in enumerate(folds):
        gt=np.flatnonzero(fold_g==i)
        assert not set(g[tr])&set(g[te]) and not set(g[tr])&set(gg[gt])
        tasks.extend([delayed(fit)(name,i,tr,te,X[:,j,:],y,gt,gx) for j,name in enumerate(conditions)])
        tasks.append(delayed(fit)('grid',i,np.flatnonzero(fold_g!=i),gt,gx,gy,gt,gx))
    pred={k:np.full(len(y),np.nan) for k in conditions}
    grids={k:np.full(len(gy),np.nan) for k in ['50ms','grid']}
    for name,i,te,v,gt,gv in Parallel(n_jobs=limits.single_worker(jobs),verbose=5,prefer='threads')(tasks):
        if name=='grid':grids['grid'][te]=v
        else:pred[name][te]=v
        if gv is not None:grids['50ms'][gt]=gv
    for fn,probs,ids,folds_used,truth in [('matched',pred,g,fold_a,y),('grid',grids,gg,fold_g,gy)]:
        pd.DataFrame(dict(pid=ids,fold=folds_used,y=truth,**probs)).to_csv(out/(fn+'_oof.csv'),index=False)

    assert len(y)==19450 and len(gy)==154624
if __name__=='__main__':
    slot=limits.claim()
    analyse()
