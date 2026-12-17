"""Causal right-thigh control within tandem gait. Bounded sequential reads."""
import limits
if __name__=='__main__': _guard=limits.claim()
from causal_signals import *
from causal_windows import compact
from causal_predict import loadfile,evaluate,collect
import io
def safe_read(path,cols):
 # Limit this task to one raw record in memory and pace one MiB reads.
 assert path.stat().st_size<64*1024**2
 buf=io.BytesIO()
 with path.open('rb') as f:
  while True:
   t=time.monotonic()
   b=f.read(1024**2)
   if not b:break
   buf.write(b)
   time.sleep(max(0,len(b)/(24*1024**2)-(time.monotonic()-t)))
 assert buf.tell()==path.stat().st_size
 buf.seek(0)
 df=pd.read_csv(buf,usecols=lambda k:k in cols,low_memory=False)
 return df
def trio():
 z=loadfile('lb')
 path=dt/'tandem.npz'
 if not path.exists():
  d=order('full').query('task=="tandemgait"')
  i=np.isin(z['rec'],d.id.values)
  z={k:v[i] for k,v in z.items()}
  z['thigh']=np.full_like(z['sg'],np.nan)
  columns=[[name+'_Acc_'+axis for axis in 'XYZ'] for name in ['LowerBack','R_MidLatThigh']]
  cnt=0;total=0
  for r in d.itertuples():
   j=z['rec']==r.id
   if r.trimmed or not np.isfinite(z['chest'][j]).all():continue
   f=base/'data'/r.cohort/r.filename
   total+=f.stat().st_size
   assert total<3_500_000_000
   a=safe_read(f,sum(columns,[]))
   if not set(columns[1])<=set(a.columns):continue
   assert np.array_equal(a[columns[0]].to_numpy(float),load('full',r.id)[0])
   v=a[columns[1]].to_numpy(float)
   if not np.isfinite(v).all() or not np.ptp(v,axis=0).any():continue
   z['thigh'][j]=compact(v,z['t'][j]-100,'sg')
   cnt+=1
   if cnt%25==0:log('Thigh',cnt,'read MB',round(total/1e6))
  save(path,**z)
  log('complete thigh records',cnt,'raw bytes',total)
 else:z=loadfile('tandem')
 for target in ['mark','stagger']:
  for model in ['sg','chest','thigh','remote','trio']:
   evaluate(z,'tandem',target,model,0,'thigh',True,True)
 collect()
if __name__=='__main__':
 setup()
 trio()
