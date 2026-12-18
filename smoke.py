"""Test the analysis offline using synthetic signals."""
import limits
slot=limits.claim()
from causal_predict import setup,np,calibrate,metrics
from causal_signals import check,filt
from causal_windows import compact,target
from evaluate import rf,features,starts,truncate_features
from causal_thigh import safe_read
from causal_ap import apdraw
from causal_audit import run_checks
setup()
v=np.random.default_rng(401).normal(size=(1200,3))
check(v)
for k in ('sg','butter','ema','raw'):
 assert np.allclose(compact(v,np.array([200]),k),compact(v[:300],np.array([200]),k))
z=np.zeros(1200,dtype=int)
z[155]=z[204]=z[205]=1
assert target(z,np.array([50,100]))[:,0].tolist()==[2,1]
y=np.zeros(240,dtype=int);y[:2]=1
s=np.zeros(len(y));s[:3]=.8
assert calibrate(y,s)==.8
s[:5]=.8
assert calibrate(y,s)>1
print('Synthetic prefix, target-boundary, and threshold checks passed.')
