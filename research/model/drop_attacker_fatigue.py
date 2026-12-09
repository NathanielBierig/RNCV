"""Re-score v0.8 with the attacker-fatigue term shrunk to no effect (owner decision 2026-12-06).
    python -I research/model/drop_attacker_fatigue.py      (rncv venv or any with numpy)
Same mechanism as v0.8's lean drop: prior sd 0.05 and no coach mean, so the weight stays at x1.0."""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import model_v07 as m
import run_v07_coach as rc
import state_model as sm
from run_v03 import boot_diff
import explore_v08 as ev

def main():
    rc.setup()
    rows = sm.load(); m.D0.update(m.round_d0(rows))
    cards = list(csv.DictReader(open(m.HERE / "priors_v07.csv", encoding="utf-8")))
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    sm.USE_FATIGUE = False
    res = {"always the average": sm.leave_one_fight_out_base_rate(rows), "v0.8 (fatigue x0.6 prior)": ev.run(rows, cards)}
    m.RIDGE_BY["fatigue"] = 0.05; rc.COACH.pop("fatigue", None); rc.setup()
    res["v0.8 without attacker fatigue"] = ev.run(rows, cards)
    print(f"{len(rows)} attempts, {len({r['fight_id'] for r in rows})} fights, leave-one-fight-out\n")
    print(f"{'model':34s} {'Brier@2s':>9s} {'Brier all-sec':>14s} {'logloss@2s':>11s}")
    for k, v in res.items():
        bl, bt, ll = sm.forecast_scores(v); print(f"{k:34s} {bl:9.3f} {bt:14.3f} {ll:11.3f}")
    a, b = res["v0.8 without attacker fatigue"], res["v0.8 (fatigue x0.6 prior)"]
    d, ci = boot_diff(a, b); print(f"\nwithout minus with: {d:+.4f}  95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    beta, cov = rc.fit_cov(rows, cards); i = 2 + m.FEATS.index("fatigue")
    print(f"fatigue weight, all data: x{np.exp(beta[i]):.2f}")
    r = next(q for q in rows if q["video_url"].startswith("pantoja_asakura"))
    bc, cv = rc.fit_cov([q for q in rows if q["fight_id"] != r["fight_id"]], cards)
    print("Pantoja (fight left out), finish % over time without fatigue:")
    for a_, b_, x in m.segments(r):
        if abs(a_ - 6.6) < 1e-6 or abs(a_ - 10) < 1e-6 or abs(a_ - 14.9) < 1e-6 or a_ == 0:
            print(f"  {a_:5.1f} s  {100 * sm.predict(bc, x, sample=False):3.0f}%")
    x = m.segments(r)[-1][2]; print(f"  last segment {100 * sm.predict(bc, x, sample=False):.0f}%")
main()
