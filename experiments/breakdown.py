import sys;sys.path[:0]=['src','experiments']
import importlib,pickle,numpy as np,pandas as pd,datetime as dt
R=pickle.load(open('experiments/lag.pkl','rb'));m=importlib.import_module('26_line_model');bt=importlib.import_module('16_backtest_pit')
NEW="tgapc mkt_total mtgap mtgapc mtslate drift overs over1 over_all tmove1 tmove_all favorite games".split()
OLD=[c for c in m.TOTAL_COLS if c[2:] not in NEW]
prep=lambda D:{s:m.with_reference(d.dropna(subset=['hp','t_open','t_close']),'t_open','t_open') for s,d in D.items()}
K,F=prep(R['prev night known']),prep(R['prev night unknown'])
g={x['id']:x for s in(2025,2026,2027) for x in bt.load(s,'games')}
top={'SEC','Big Ten','Big 12','ACC','Big East'};mid={'A-10','Atlantic 10','Mountain West','American','WCC','MVC','Missouri Valley'}
cut=dt.date(2026,1,1);out=[]
def wl(r):
    w,l=(r>0).sum(),(r<0).sum();return f"{w}-{l} {w/max(w+l,1):.1%} (+/-{100/max(w+l,1)**.5:.0f})"
for lab,T in(('trained as live is now',K),('trained to match',F)):
    for name,tr,te in(('Jan-Apr 26',T[2026][T[2026].day<cut],F[2026][F[2026].day>=cut]),('Nov-Dec 26',T[2026],F[2027]),('Feb-Apr 25',pd.concat([T[2026],T[2027]]),F[2025])):
        p=np.asarray(m.movement(tr,te,OLD,(tr.t_close-tr.t_open).to_numpy()));s=np.sign(p)
        d=te.assign(p=p,s=s,res=s*(te.hp+te.ap-te.t_open),clv=s*(te.t_close-te.t_open),per=name)
        d=d[(d.p.abs()>=1.5)&(s*(d.model_total-d.t_open)>=2)];print(lab,name,wl(d.res),'CLV %.2f'%d.clv.mean())
        if lab=='trained to match': out.append(d)
d=pd.concat(out)
C=lambda i:{g[i]['homeConference'],g[i]['awayConference']}
print(sorted({c for i in d.id for c in C(i) if c}))
d['tier']=['big five' if C(i)&top else 'next tier' if C(i)&mid else 'small' for i in d.id]
d['month']=[f'{x:%m}' for x in pd.to_datetime(d.day)];d['side']=np.where(d.s>0,'over','under');d['confgame']=np.where(d.x_confgame>0,'conf','nonconf')
d['size']=np.where(d.p.abs()>=2.5,'2.5+',np.where(d.p.abs()>=2,'2-2.5','1.5-2'));d['level']=pd.cut(d.t_open,[0,140,150,300]).astype(str)
b=np.random.default_rng(0);G=(d.res>0).astype(float).where(d.res!=0);print('ALL',wl(d.res),'CLV',d.clv.mean().round(2),'graded clusters',d.day.nunique())
q=d.assign(w=(d.res>0),n=(d.res!=0)).groupby('day')[['w','n']].sum().to_numpy();x=q[b.integers(0,len(q),(5000,len(q)))].sum(1);print('95% win',np.percentile(x[:,0]/x[:,1],[2.5,97.5]))
for c in('tier','month','side','confgame','size','level'):
    for k,z in d.groupby(c): print(c,k,'|',wl(z.res),'CLV %.2f'%z.clv.mean(),'|',' ; '.join(f"{p} {wl(y.res)} {y.clv.mean():+.1f}" for p,y in z.groupby('per')))
