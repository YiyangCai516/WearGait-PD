"""Paired AP and threshold-split checks on frozen scores. No recalibration."""
import limits
if __name__=='__main__':_guard=limits.claim()
from causal_predict import *
from sklearn.metrics import average_precision_score

def apdraw(p,y,g,weights):
 # Compute each participant's contribution to counts above every distinct
 # positive score. This preserves ties and avoids bootstrap expansion.
 vals,ix=np.unique(p[y==1],return_inverse=True)
 ids=np.unique(g,return_inverse=True)[1]
 nt=np.zeros((len(set(g)),len(vals)))
 for i in range(len(nt)):
  v=np.sort(p[ids==i])
  nt[i]=len(v)-np.searchsorted(v,vals,side='left')
 hits=np.zeros_like(nt);np.add.at(hits,(ids[y==1],ix),1)
 out=[]
 for i in range(0,len(weights),250):
  w=weights[i:i+250]
  totals=w@nt
  exact=w@hits
  tp=exact[:,::-1].cumsum(1)[:,::-1]
  out.extend(((tp/np.maximum(1,totals))*exact).sum(1)/exact.sum(1))
 assert np.isclose(out[0],average_precision_score(y,p),atol=1e-10)
 for k in [1,4]:
  assert np.isclose(out[k],average_precision_score(y,p,sample_weight=weights[k][ids]))
 return np.array(out)
def run():
 setup()
 ids=encode(loadfile('lb')['rec']).pid.to_numpy()
 rng=np.random.default_rng(20261218)
 w=np.vstack([np.ones(184),rng.multinomial(184,np.ones(184)/184,size=5000)])
 scores=[];delta={}
 for key in ['sg_50_all','task_50_all','both_50_aligned']:
  with np.load(dt/('lb_stagger_'+key+'_test.npz')) as z:
   ap=apdraw(z['prob'],z['y'],ids[z['idx']],w)
   assert len(set(ids[z['idx']]))==184
   if key!='both_50_aligned':assert np.array_equal(z['idx'],np.arange(len(ids)))
   delta[key]=ap
 delta['paired_sg_minus_task']=delta['sg_50_all']-delta['task_50_all']
 for k,v in delta.items():
  lo,hi=np.quantile(v[1:],[.025,.975])
  scores.append(dict(comparison=k,estimate=v[0],lower=lo,upper=hi))
 pd.DataFrame(scores).to_csv(pub/'stagger_AP.csv',index=False)
 print(pd.DataFrame(scores).round(6))
if __name__=='__main__':run()
