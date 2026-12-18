"""Evaluate regular forecasts on held-out participants and across regions."""
import limits
if __name__=='__main__': _guard=limits.claim()
from causal_signals import *
from causal_windows import gaps,filters
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn import __version__ as skver
from sklearn.model_selection import StratifiedKFold

def design():
 a=meta().drop_duplicates('pid').sort_values('pid').reset_index(drop=True)
 a['region']=np.where(a.site=='Seattle','Seattle','Hopkins')
 # Use the same participant splits for all sensors and outcomes, regardless of event counts.
 a['fold']=-1
 for j,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=719).split(a,a.cohort+'_'+a.region)):
  a.loc[te,'fold']=j
 assert a.pid.is_unique and a['fold'].min()==0
 return a[['pid','cohort','site','region','fold']].set_index('pid')
def splits(a):
 f=a['fold'].to_numpy();se=a.region.to_numpy()=='Seattle'
 for j in range(5):
  yield 'grouped',j,(f!=j)&(f!=(j+1)%5),f==(j+1)%5,f==j
 yield 'Hopkins_to_Seattle',-1,~se&(f!=0),~se&(f==0),se
 yield 'Seattle_to_Hopkins',-1,se&(f!=0),se&(f==0),~se
def calibrate(y,p):
 # Maximise hits while allowing at most one false positive per minute on the calibration set.
 # Select the most conservative threshold among ties. Treat score ties as one group.
 ix=np.argsort(-p);s=p[ix];z=y[ix]
 ends=np.where(np.r_[s[1:]!=s[:-1],True])[0]
 hits=np.r_[0,np.cumsum(z)[ends]]
 fp=np.r_[0,ends+1]-hits
 best=np.argmax(np.where(120*fp<=len(z),hits,-1))
 cut=1.1 if best==0 else s[ends[best-1]]
 assert ((p>=cut)&(y==0)).sum()*120<=len(z)
 return cut
def metrics(y,p,q,g):
 n=len(y);pos=int(y.sum());tp=int(y[q].sum());fp=int(q.sum()-tp)
 return dict(people=len(np.unique(g)),windows=n,positive=pos,people_positive=len(np.unique(g[y==1])),prevalence=pos/n,ap=average_precision_score(y,p) if pos else np.nan,auc=roc_auc_score(y,p) if 0<pos<n else np.nan,tp=tp,fp=fp,recall=tp/pos if pos else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,fp_min=120*fp/n)
def robust(y,q,g):
 ids,r=np.unique(g,return_inverse=True)
 z=np.bincount(4*r+2*y+q.astype(int),minlength=4*len(ids)).reshape(-1,4)
 b=np.random.default_rng(20261218).integers(len(ids),size=(5000,len(ids)))
 tn,fp,fn,tp=z[b].sum(1).T
 out={}
 for k,v in [('recall',tp/np.maximum(1,fn+tp)),('fp_min',120*fp/(tn+fp+fn+tp))]:
  out[k+'_low'],out[k+'_high']=np.quantile(v,[.025,.975])
 return out
def encode(rec):
 m=meta().set_index('id')
 a=m.loc[rec,['pid','task']].reset_index(drop=True)
 return a.join(design(),on='pid',validate='m:1')
def matrix(z,name):
 if name=='both':return np.column_stack([z['sg'],z['chest']])
 if name=='remote':return np.column_stack([z['chest'],z['thigh']])
 if name=='trio':return np.column_stack([z['sg'],z['chest'],z['thigh']])
 if name=='sg8':return merge('sg')['gx']
 return z[name]
def loadfile(name):
 with np.load(dt/(name+'.npz')) as s:return {k:s[k] for k in s.files}
def evaluate(z,source,task,model,j,common,site=True,holdout=False):
 lead=int(gaps[j]*10)
 k=f'{source}_{task}_{model}_{lead}_{common}'
 output=dt/(k+'.csv')
 if output.is_file():return
 eligible=z[task][:,j]>=0
 if common=='aligned':eligible&=np.isfinite(z['chest']).all(1)
 if common=='recent_free':eligible&=~z['recent']
 if common=='tandem':eligible&=z['tandem']
 if common=='thigh':eligible&=np.isfinite(z['thigh']).all(1)&np.isfinite(z['chest']).all(1)
 y=(z[task][eligible,j]>0).astype(int)
 a=encode(z['rec'][eligible]);g=a.pid.to_numpy();r=a.task.to_numpy()
 if model!='task':
  X=matrix(z,model)[eligible]
  assert np.isfinite(X).all()
 header=dict(source=source,target=task,features=model,gap_ms=lead,coverage=common)
 out=[];calib=[];details=[]
 forecast=np.full(len(y),np.nan);alarmed=np.zeros(len(y),bool)
 for split,fold,tr,va,te in splits(a):
  if not site and split!='grouped':continue
  assert not (set(g[tr])&set(g[va]) or set(g[tr])&set(g[te]) or set(g[te])&set(g[va]))
  assert (tr.astype(int)+te.astype(int)+va.astype(int)==1).all()
  if split!='grouped':assert set(a.region[te]).isdisjoint(a.region[~te])
  if model=='task':
   means={v:y[tr&(r==v)].mean() for v in np.unique(r[tr])}
   scores=pd.Series(r).map(means).fillna(y[tr].mean()).to_numpy()
   v=scores[va];p=scores[te]
  else:
   clf=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=9,learning_rate=.1,min_samples_leaf=60,l2_regularization=1.,max_bins=63,early_stopping=False,random_state=42)
   clf.fit(X[tr],y[tr])
   v=clf.predict_proba(X[va])[:,1]
   p=clf.predict_proba(X[te])[:,1]
  cut=calibrate(y[va],v);q=p>=cut
  cal=metrics(y[va],v,v>=cut,g[va])
  m=metrics(y[te],p,q,g[te])
  calib.append(dict(**header,split=split,fold=fold,training_people=len(set(g[tr])),training_positive=int(y[tr].sum()),validation_people=cal['people'],validation_positive=cal['positive'],validation_fp_min=cal['fp_min'],validation_recall=cal['recall'],threshold=cut,**m))
  if split=='grouped':
   assert np.isnan(forecast[te]).all()
   forecast[te]=p;alarmed[te]=q
  else:
   out.append(dict(**header,split=split,**m,**robust(y[te],q,g[te])))
 assert np.isfinite(forecast).all()
 out.insert(0,dict(**header,split='grouped',**metrics(y,forecast,alarmed,g),**robust(y,alarmed,g)))
 if holdout:
  for col in ['cohort','task']:
   for name,ii in a.groupby(col).indices.items():
    details.append(dict(**header,group=col,value=name,**metrics(y[ii],forecast[ii],alarmed[ii],g[ii])))
  save(dt/(k+'_test.npz'),prob=forecast,q=alarmed,y=y,idx=np.where(eligible)[0])
  pd.DataFrame(details).to_csv(dt/(k+'_strata.csv'),index=False)
 pd.DataFrame(calib).to_csv(dt/(k+'_folds.csv'),index=False)
 pd.DataFrame(out).to_csv(output,index=False)
 log(k,'positives',int(y.sum()),'AP %.5f recall %.4f FP/min %.3f'%(out[0]['ap'],out[0]['recall'],out[0]['fp_min']))
def collect():
 paths=[p for p in dt.glob('*.csv') if '_mark_' in p.name or '_stagger_' in p.name]
 for suffix,fn in [('','regular'),('_folds','calibration'),('_strata','strata')]:
  use=[p for p in paths if (p.stem.endswith(suffix) if suffix else not p.stem.endswith(('_folds','_strata')))]
  if use:pd.concat([pd.read_csv(f) for f in sorted(use)],ignore_index=True).to_csv(pub/(fn+'.csv'),index=False,float_format='%.10g')
def run():
 log('sklearn',skver)
 design().to_csv(dt/'participants.csv')
 lb=loadfile('lb');ch=loadfile('chest')
 lb['tandem']=encode(lb['rec']).task.to_numpy()=='tandemgait'
 for t in ['mark','stagger']:
  for s in ['sg','task']:
   evaluate(lb,'lb',t,s,0,'all',True,True)
  for s in ['sg','chest','both']:
   evaluate(lb,'lb',t,s,0,'aligned',True,s=='both')
  collect()
 evaluate(ch,'chest','stagger','chest',0,'all',True,True)
 evaluate(lb,'lb','stagger','both',0,'aligned',True,True)
 evaluate(lb,'lb','stagger','sg',0,'recent_free',False)
 evaluate(lb,'lb','stagger','sg',0,'tandem',False)
 for t in ['mark','stagger']:
  for s in ['butter','ema','raw','sg8']:
   evaluate(lb,'lb',t,s,0,'all',False)
  collect()
 for j in range(1,len(gaps)):
  for t in ['mark','stagger']:
   evaluate(lb,'lb',t,'sg',j,'all',True,True)
  collect()
 log('Regular analysis done.')
if __name__=='__main__':
 setup()
 run()

