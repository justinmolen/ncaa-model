import sys;sys.path[:0]=['src','experiments']
import importlib,pickle,numpy as np,pandas as pd,datetime as dt,os
cache='experiments/lag.pkl'
if not os.path.exists(cache):
    pickle.dump({n:importlib.import_module(m).build(first_out=2025) for n,m in(('prev night known','26_line_model'),('prev night unknown','lagmodel'))},open(cache,'wb'))
R=pickle.load(open(cache,'rb'));m=importlib.import_module('26_line_model')
NEW="tgapc mkt_total mtgap mtgapc mtslate drift overs over1 over_all tmove1 tmove_all favorite games".split()
OLD=[c for c in m.TOTAL_COLS if c[2:] not in NEW]
rng=np.random.default_rng(1);keep=[]
for n,D in R.items():
    P={s:m.with_reference(d.dropna(subset=['hp','t_open','t_close']),'t_open','t_open') for s,d in D.items()}
    a=P[2026];j=a.day>=dt.date(2026,1,1)
    for name,tr,te in(('Jan-Apr 26',a[~j],a[j]),('Nov-Dec 26',a,P[2027]),('Feb-Apr 25',pd.concat([a,P[2027]]),P[2025])):
        z={}
        for k,c in(('old',OLD),('new',m.TOTAL_COLS)):
            p=np.asarray(m.movement(tr,te,c,(tr.t_close-tr.t_open).to_numpy()));s=np.sign(p);mv=(te.t_close-te.t_open).to_numpy()
            ok=(np.abs(p)>=1.5)&(s*(te.model_total-te.t_open)>=2);r=(s*(te.hp+te.ap-te.t_open))[ok];w,l=(r>0).sum(),(r<0).sum()
            z[k]=np.abs(p-mv.clip(-8,8))
            print(f"{n:18s} {name} {k}: {w}-{l} {w/(w+l):.1%} CLV {(s*mv)[ok].mean():+.2f} corr {np.corrcoef(p,mv.clip(-8,8))[0,1]:.3f} miss {z[k].mean():.3f}")
            if k=='new': keep.append(te.assign(run=n,per=name,pred=p,pick=ok,res=s*(te.hp+te.ap-te.t_open),clv=s*mv,side=s))
        g=pd.Series(z['new']-z['old']).groupby(np.array(te.day)).agg(['sum','count']).to_numpy();b=g[rng.integers(0,len(g),(4000,len(g)))].sum(1);q=b[:,0]/b[:,1]
        print('      miss change %.3f (95%% %.3f to %.3f)'%((z['new']-z['old']).mean(),*np.percentile(q,[2.5,97.5])))
pickle.dump(pd.concat(keep),open('experiments/keep.pkl','wb'))
