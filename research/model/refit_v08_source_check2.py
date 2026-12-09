import sys, math
sys.path.insert(0,'.')
import numpy as np
import refit_v08_all as R
import state_model as sm, model_v07 as m, run_v07_coach as rc
from run_v03 import boot_diff
cards=R.setup()
rows=R.usable(R.read(R.ROOT/'phase3_labels/labels.csv'))
old=R.usable(R.read(sys.argv[1]))
sm.selected=lambda r:1.0 if r['found_via']=='finish_list' else 0.0
for nm,rs in (('old',old),('all',rows)):
    m.D0.clear(); m.D0.update(m.round_d0(rs))
    print(nm,'source-aware multipliers (priors+labels):')
    for f,(v,lo,hi) in R.mult_table(rs,cards).items():
        if f in('legs_hooks','chin_tucked','def_fatigue'): continue
        print(f'  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})')
    # source-aware labels only: Firth with finish_list indicator
    import prereg_analysis as pa
    def row(r):
        st=sm.state_at(r,sm.LANDMARK)
        arm={"under_chin":1.0,"over_jaw":0.0}.get(st.get("choke_arm_position",""))
        g,c=st.get("rnc_style",""),st.get("control","")
        f4,ot=(1.0,0.0) if g=="figure_four" else (0.0,1.0) if g in("palm_to_palm","gable","wrist_pull") else (0.0,0.0) if g in("one_arm","short_choke") else (None,None)
        bt,ho=(1.0,0.0) if c=="body_triangle" else (0.0,1.0) if c=="two_hooks" else (0.0,0.0) if c in("one_hook","none") else (None,None)
        b=lambda k:{"True":1.0,"False":0.0}.get(st.get(k,""))
        x=[1.0,sm.selected(r),arm,f4,ot,bt,ho,b("defender_two_on_one"),b("choking_hand_tucked"),b("opponent_flattened")]
        return None if None in x else x
    pairs=[(row(r),r['outcome'] in sm.SUCCESS) for r in rs if row(r)]
    X=np.array([x for x,_ in pairs]);y=np.array([v for _,v in pairs],float)
    beta,pl=pa.firth(X,y)
    print(nm,f'labels-only WITH source indicator ({len(y)} attempts, {int(y.sum())} finishes):')
    for j,f in enumerate(R.FEAT,start=2):
        lo,hi=pa.profile_ci(X,y,j,beta,pl)
        print(f'  {f:12s} x{math.exp(beta[j]):.2f} ({math.exp(lo):.2f}-{math.exp(hi):.2f})')
# holdout
m.D0.clear(); m.D0.update(m.round_d0(rows))
oldf={r['fight_id'] for r in old}
new=[r for r in rows if r['fight_id'] not in oldf]
beta=m.fit(old,cards)
pr=[];bs=[]
rate_fl=np.mean([r['outcome'] in sm.SUCCESS for r in old if r['found_via']=='finish_list'])
rate_c=np.mean([r['outcome'] in sm.SUCCESS for r in old if r['found_via']!='finish_list'])
for r in new:
    s=bool(sm.selected(r)); dur=sm.duration(r)
    p=sm.predict(beta,m.x_at(r,min(sm.LANDMARK,dur)),sample=s)
    segs=[((bb-a)/dur,sm.predict(beta,x,sample=s)) for a,bb,x in m.segments(r)]
    y=float(r['outcome'] in sm.SUCCESS); pr.append((y,p,segs,r))
    q=rate_fl if s else rate_c; bs.append((y,q,[(1.0,q)],r))
for tag,v in(('frozen v0.8, source-aware',pr),('old source-specific base rates',bs)):
    bl,bt,ll=sm.forecast_scores(v); print(tag,f'Brier@2s {bl:.3f} all-sec {bt:.3f} logloss {ll:.3f}')
d,ci=boot_diff(pr,bs); print(f'diff {d:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] n={len(pr)}')
from itertools import product
y=np.array([a for a,_,_,_ in pr]);p=np.array([b for _,b,_,_ in pr])
print('rates old fl/cand',rate_fl,rate_c,'new finishes by source',{s:(sum(1 for r in new if (r['found_via']=='finish_list')==s and r['outcome'] in sm.SUCCESS),sum(1 for r in new if (r['found_via']=='finish_list')==s)) for s in(True,False)})
