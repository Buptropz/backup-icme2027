"""Review checks. Read only original results and per-instance caches, write to review/."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

out=Path(__file__).resolve().parent
root=out.parent
group=['ds','net','head','k']
d=pd.read_csv(root/'results/main-draws.csv.gz').query('group=="feats" and head in ["blend","ridge"]').copy()
assert len(d)==9216
x=d.groupby(group).mean(numeric_only=True).drop(columns=['draw'])
assert len(x)==144
assert d.groupby(group).size().eq(64).all()
assert np.allclose(d.gain,d.rescue-d.loss)
assert np.allclose(d.below25,d.floor25-d.neg25)
assert np.allclose(d.effect25,d.rand25-d.neg25)
assert np.allclose(d.net25,d.acc25-d.old)
assert np.allclose(d.save25,d.loss-d.neg25)
assert (d.loss.ge(d.neg10)&d.neg10.ge(d.neg25)&d.neg25.ge(d.neg50)).all()
print('Primary',len(d),len(x))
print('Original and interpolated accuracy and flip rates')
for w in ['10','25','50']:
 a=x['drop'+w]; b=x['save'+w]; net=x['net'+w]
 print(w,'accuracy drop >0, >0.5, >1, mean,max',sum(a>0),sum(a>.5),sum(a>1),a.mean(),a.max(),'drop > N gain',sum(a>b),'net gain',sum(net>0),'B>0',sum(x['below'+w]>0),'I>0',sum(x['effect'+w]>0))
print('delta P, delta N vs refit',-(x.save25+x.drop25).mean(),-x.save25.mean())
print('heads')
print(d.groupby('head')[['gain','drop25','save25','effect25','below25']].mean())
print(x.groupby('head').drop25.apply(lambda z:sum(z>0)))
g=d.groupby(group).below25
x['B_lo']=g.mean()-t.ppf(.975,63)*g.std()/8
x['B_hi']=g.mean()+t.ppf(.975,63)*g.std()/8
x['B_lo_simul']=g.mean()-t.ppf(1-.025/144,63)*g.std()/8
print('positive B means vs pointwise lower vs Bonferroni (conditional on fixed queries)',sum(x.below25>0),sum(x.B_lo>0),sum(x.B_lo_simul>0))
print('draw-level positives',sum(d.below25>0),len(d),'minimum fraction by setting',d.assign(pos=d.below25>0).groupby(group).pos.mean().min())
print(x.nsmallest(8,'below25')[['below25','B_lo','B_hi']])
print('dataset leave-one-out')
for ds in d.ds.unique():
 print(ds,d[d.ds!=ds][['below25','dualbelow25','effect25','drop25']].mean().round(3).values)
# Hypothetical baseline deploy old model at random with prob r, full model otherwise.
# Choose r analytically per setting for equal expected ACC using test summaries.
# Post-hoc reference only, not a tuned deployment rule.
x['r']=(x.drop25/x.gain).where(x.drop25.between(0,x.gain))
x['rand_keep_at_same_acc']=(1-x.r)*x.loss
f=x[(x.r>=0)&(x.r<=1)]
print('posthoc same acc randomized retention feasible settings',len(f),'wins',sum(f.neg25<f.rand_keep_at_same_acc),'NFR',f.neg25.mean(),f.rand_keep_at_same_acc.mean())
r=x.drop25.mean()/x.gain.mean()
assert 0<=r<=1 and np.isclose(r*x.old.mean()+(1-r)*x.full.mean(),x.acc25.mean())
print('overall same-accuracy randomized retention',r,(1-r)*x.loss.mean())
x['fixes25']=x.net25+x.neg25
print(x[['full','acc25','loss','neg25','rescue','fixes25']].mean())
x.to_csv(out/'draw_checks.csv',float_format='%.8f')
z=pd.read_csv(root/'results/paths.csv.gz')
print('multiple rounds',z.groupby('weight')[['a1','a8','intermediate','total','n48']].mean().to_string())
print(z.groupby(['head','weight'])[['intermediate','total']].mean().to_string())
ex=json.loads((root/'results/exclude.json').read_text())
def read(name,net,k,head,which):
 file=root/'cache/runs'/f'feats--{name}--{net}--{k}--{head}.npz'
 with np.load(file) as a:
  assert int(a['h'])==16
  y=a[which]
 return np.delete(y,ex['feats--'+name],axis=1)
def bound_at_old_accuracy(p):
 # All old performance is matched, number of errors may be fractional.
 # For a=mean(p) the maximizer in the dual is in {0,1/H,...,1}.
 acc=p.mean(1)
 bins=np.stack([np.bincount(row,minlength=17) for row in np.rint(p*16).astype(np.uint8)])
 cumulative=bins.cumsum(1)
 total=np.sum(bins,1)
 t=np.arange(17)/16
 all_t=(np.cumsum(bins*t,axis=1)+(total[:,None]-cumulative)*t)/total[:,None]-acc[:,None]*t
 return all_t.max(1)
rows=[]
for (ds,net,head,k),v in x.iterrows():
 p=read(ds,net,k,head,'old')/16.
 ref=read(ds,net,k,head,'full')
 assert abs(100*(p*(1-ref)).mean()-v.loss)<1e-7
 # At weight 1, copy incumbent. I=V, B=L(old).
 copy_B=100*bound_at_old_accuracy(p).mean()
 copy_I=100*(p*(1-p)).mean()
 assert abs(100*p.mean()-v.old)<1e-7
 for alt in ['blend' if head=='ridge' else 'ridge']+(['gda'] if net=='ViT-B-16' and k>1 else []):
  b=read(ds,net,k,alt,'full')
  acc=100*b.mean()
  n=100*(p*(1-b)).mean()
  rows.append(dict(ds=ds,net=net,k=k,head=head,alt=alt,copy_B=copy_B,copy_I=copy_I,acc25=v.acc25,neg25=v.neg25,alt_acc=acc,alt_n=n,
                   dominates=acc>=v.acc25 and n<=v.neg25,
                   beats_refit=acc>=v.full and n<=v.loss))
c=pd.DataFrame(rows)
c.to_csv(out/'incumbents.csv',index=False,float_format='%.8f')
for (h,a),m in c.groupby(['head','alt']):
 print(h,a,len(m),m.dominates.sum(),m.beats_refit.sum(),m[['acc25','neg25','alt_acc','alt_n']].mean().round(3).values)
print(c[c.dominates].to_string(index=False))
c=c[c.alt!='gda']
print('copy endpoint',c[['copy_B','copy_I']].mean().values, sum(c.copy_B>0),sum(c.copy_I>0))
assert len(c)==144
summary=pd.DataFrame([
 ('full_refit', x.full.mean(),x.rescue.mean(),x.loss.mean(),0,x.lower.mean()-x.loss.mean()),
 ('matched_25',x.acc25.mean(),x.fixes25.mean(),x.neg25.mean(),x.effect25.mean(),x.below25.mean()),
 ('shuffled_25',x.acc25.mean(),(x.net25+x.rand25).mean(),x.rand25.mean(),0,(x.floor25-x.rand25).mean()),
 ('retain_all',x.old.mean(),0,0,c.copy_I.mean(),c.copy_B.mean()),
 ('random_retention_overall',(1-r)*x.full.mean()+r*x.old.mean(),(1-r)*x.rescue.mean(),(1-r)*x.loss.mean(),np.nan,np.nan)
],columns=['policy','accuracy_pct','positive_flips_pct','negative_flips_pct','I_pp','B_pp'])
assert np.allclose(summary.accuracy_pct-x.old.mean(),summary.positive_flips_pct-summary.negative_flips_pct)
summary.to_csv(out/'comparisons.csv',index=False,float_format='%.8f')
print(summary.to_string(index=False))
