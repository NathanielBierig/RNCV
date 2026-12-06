# Fatigue vs time vs state: can the labels separate them? Read-only on the model. Run: python -I research/model/fatigue_separability.py (ufc-cv venv, from repo root). See reports/fatigue_separability.md
import sys, math, numpy as np, pandas as pd
sys.path.insert(0,'research/model')
import state_model as sm
sm.USE_FATIGUE=True
rows=sm.load()
pp=[]
for i,r in enumerate(rows):
    dur=sm.duration(r); y=int(r['outcome'] in sm.SUCCESS)
    nb=int(math.ceil(dur))
    for k in range(nb):
        x=sm.x_at(r,min(k+0.5,dur-1e-6))
        pp.append([i,k+0.5,int(y and k==nb-1),*x])
A=np.array(pp,float); fight=np.array([rows[int(i)]['fight_id'] for i in A[:,0]])
t=A[:,1]; ev=A[:,2]; arm=A[:,4]; lock=A[:,5]; fat=A[:,-1]
print('person-seconds',len(A),'finishes',int(ev.sum()))
# how much of fatigue(t) is just time?
print('corr(t,fat)',np.corrcoef(t,fat)[0,1])
Z=np.c_[np.ones(len(t)),t,arm,lock]
b=np.linalg.lstsq(Z,fat,rcond=None)[0]; res=fat-Z@b
print('R2 of fat on t+arm+lock',1-res.var()/fat.var(),' residual sd',res.std(),' fat sd',fat.std())
def fit(X,y,l2=1e-3):
    b=np.zeros(X.shape[1])
    for _ in range(50):
        p=1/(1+np.exp(-X@b)); W=p*(1-p)
        H=X.T@(X*W[:,None])+l2*np.eye(X.shape[1]); g=X.T@(y-p)-l2*b
        s=np.linalg.solve(H,g); b+=s
        if np.abs(s).max()<1e-8: break
    return b
def boot(X,y,nb=400,seed=0):
    rng=np.random.default_rng(seed); u=np.unique(fight); idx={f:np.where(fight==f)[0] for f in u}
    out=[]
    for _ in range(nb):
        s=rng.choice(u,len(u)); ii=np.concatenate([idx[f] for f in s])
        try: out.append(fit(X[ii],y[ii]))
        except Exception: pass
    return np.array(out)
def rep(name,X,cols):
    b=fit(X,ev); B=boot(X,ev)
    print(f'\n{name}')
    for j,c in enumerate(cols):
        lo,hi=np.percentile(B[:,j],[2.5,97.5]); print(f'  {c:10s} {b[j]:+.3f}  (OR {math.exp(b[j]):.2f})  95% CI {lo:+.2f}..{hi:+.2f}')
tt=t/10  # per 10 s
rep('A time only (per 10 s)',np.c_[np.ones(len(t)),tt],['const','time10s'])
rep('B fatigue only (0..1)',np.c_[np.ones(len(t)),fat],['const','fatigue'])
rep('C state only (arm, lock)',np.c_[np.ones(len(t)),arm,lock],['const','arm','lock'])
rep('D state + time',np.c_[np.ones(len(t)),arm,lock,tt],['const','arm','lock','time10s'])
rep('E state + fatigue',np.c_[np.ones(len(t)),arm,lock,fat],['const','arm','lock','fatigue'])
rep('F state + time + fatigue',np.c_[np.ones(len(t)),arm,lock,tt,fat],['const','arm','lock','time10s','fatigue'])
# fatigue = f(time, squeeze), so separation relies only on state differences. variance inflation
Xf=np.c_[np.ones(len(t)),arm,lock,tt]; bb=np.linalg.lstsq(Xf,fat,rcond=None)[0]; r2=1-((fat-Xf@bb)**2).sum()/((fat-fat.mean())**2).sum()
print('\nVIF of fatigue given state+time:',1/(1-r2))
# state-matched hazard by time: arm under chin AND locked all along (>=0.99)
m=(arm>=.99)&(lock>=.99)
print('\nperson-seconds with arm under chin + locked (state fixed):',m.sum(),'finishes',int(ev[m].sum()))
for a,bq in [(0,4),(4,8),(8,12),(12,20),(20,60)]:
    s=m&(t>a)&(t<=bq); print(f'  {a}-{bq}s  at-risk seconds {s.sum():3d} finishes {int(ev[s].sum()):2d} hazard/s {ev[s].mean() if s.sum() else float("nan"):.3f}')
m2=~m
print('other states:')
for a,bq in [(0,4),(4,8),(8,12),(12,20),(20,60)]:
    s=m2&(t>a)&(t<=bq); print(f'  {a}-{bq}s  at-risk seconds {s.sum():3d} finishes {int(ev[s].sum()):2d} hazard/s {ev[s].mean() if s.sum() else float("nan"):.3f}')

# P(attempt eventually finishes | still on at t) = the quantity the model's F(t) is, and the one the fatigue term shrinks
yfin=np.array([int(rows[int(i)]['outcome'] in sm.SUCCESS) for i in A[:,0]])
print('\nP(eventual finish | still on at t): all attempts | arm under chin + locked at that moment')
for a in [0,2,4,6,8,10,15,20]:
    s=(t>a)&(t<=a+1); sm_=s&m
    print(f'  t>{a:>2}s  all {yfin[s].sum():3d}/{s.sum():3d} = {yfin[s].mean():.2f}   locked {yfin[sm_].sum():3d}/{sm_.sum():3d} = {yfin[sm_].mean() if sm_.sum() else float("nan"):.2f}')
