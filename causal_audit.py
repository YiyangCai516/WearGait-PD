"""Check event counts and repeat the transfer analysis with different calibration groups."""
import limits
if __name__=='__main__':_guard=limits.claim()
from causal_predict import *
from sklearn.metrics import f1_score
def run_checks():
 setup()
 r=pd.read_csv(pub/'regular.csv');f=pd.read_csv(pub/'calibration.csv')
 assert (f.validation_fp_min<=1.00000001).all()
 idx=['source','target','features','gap_ms','coverage','split']
 assert not r.duplicated(idx).any()
 cols=['people','windows','positive','tp','fp']
 pd.testing.assert_frame_equal(r.set_index(idx)[cols].sort_index(),f.groupby(idx)[cols].sum().sort_index(),check_dtype=False)
 assert np.allclose(120*r.fp/r.windows,r.fp_min)
 assert np.allclose(r.tp/r.positive,r.recall)
 assert (f.training_people+f.validation_people+f.people<=185).all()
 print(len(r),'held-out evaluations /',len(f),'fit and validation rows')
 z=loadfile('lb')
 a=encode(z['rec']);pid=a.pid.to_numpy()
 cnt=[]
 for j,gap in enumerate(gaps):
  raw=z['stagger'][:,j];ok=raw>=0
  pth=dt/f'lb_stagger_sg_{gap*10}_all_test.npz'
  with np.load(pth) as test:
   assert np.array_equal(test['idx'],np.flatnonzero(ok)) and np.array_equal(test['y'],raw[ok]>0)
   hits=test['q']&(test['y']==1)
   who=pid[ok][hits]
  cnt.append(dict(gap_ms=gap*10,all_runs=458,starts_in_grid=int(raw[ok].sum()),bins_with_start=int((raw>0).sum()),outside_or_left_censored=int(458-raw[ok].sum()),collapsed_starts=int(raw[ok].sum()-(raw>0).sum()),starts_in_bins_with_recent_stagger=int(raw[ok&z['recent']].sum()),detected_bins=hits.sum(),people_with_detection=len(np.unique(who))))
 pd.DataFrame(cnt).to_csv(pub/'onset_audit.csv',index=False)
 print(cnt[0])
 ma=pd.read_csv(pub/'matched.csv');mo=pd.read_csv(dt/'matched_oof.csv')
 for x in ma.itertuples():
  assert np.isclose(f1_score(mo.y,mo[x.model]>.5,average='macro'),x.pooled)
 assert len(mo)==19450 and mo.groupby('pid').fold.nunique().max()==1
 # Vary the calibration group in the training region and keep the test region fixed.
 y=(z['stagger'][:,0]>0).astype(int);X=z['sg'];rot=[]
 for src in ['Seattle','Hopkins']:
  source=a.region.to_numpy()==src;te=~source
  for cal in range(5):
   va=source&(a.fold.to_numpy()==cal);tr=source&~va
   assert not (set(pid[tr])&set(pid[te]) or set(pid[va])&set(pid[te]) or set(pid[tr])&set(pid[va]))
   clf=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=9,learning_rate=.1,min_samples_leaf=60,l2_regularization=1.,max_bins=63,early_stopping=False,random_state=42).fit(X[tr],y[tr])
   v=clf.predict_proba(X[va])[:,1];p=clf.predict_proba(X[te])[:,1]
   cut=calibrate(y[va],v)
   stats=metrics(y[te],p,p>=cut,pid[te])
   if cal==0:
    first=r.query('source=="lb" and coverage=="all" and features=="sg" and gap_ms==50 and target=="stagger"')
    orig=first[first.split.str.startswith(src)].iloc[0]
    assert orig.tp==stats['tp'] and orig.fp==stats['fp']
   rot.append(dict(train_region=src,calibration_fold=cal,calibration_people=len(set(pid[va])),calibration_positive=int(y[va].sum()),threshold=cut,**stats))
 pd.DataFrame(rot).to_csv(pub/'transfer_sensitivity.csv',index=False)
 print(pd.DataFrame(rot)[['train_region','calibration_fold','tp','fp','recall','fp_min']].round(4).to_string(index=False))
 print('PASS: all denominators, label alignment, calibration constraints, matched F1 and transfer replication.')
if __name__=='__main__':run_checks()
