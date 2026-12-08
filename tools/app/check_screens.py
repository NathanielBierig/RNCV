"""One check that the three screens show the tested model's finish chance (issue #4).

    python -I tools/app/check_screens.py          (needs node on the PATH)

For the same position it compares:
  - Python: the finish model v0.8 (research/model), fitted on all labeled attempts, as export_model.py does
  - replay: tools/mvp/demo.py's own code path (demo.state_at + model_v07.x_at + state_model.predict)
  - browser app: tools/app/rncv_model.js with tools/app/model.json
  - explorer: the finish() function and constants inside docs/explorer/index.html
It also checks that model.json and the explorer carry today's Python numbers, and that neither replay script adds a
display rule on top of the model (the HP boost and the never-drops rule were removed in #4).
The replay leaves out the fight it shows when it fits the model, so its live numbers differ a little from a fit on
every fight; that is on purpose. This check uses one fit for every screen, so only the code paths are compared.
Raw values are compared: each screen then smooths the number a little (a short lag, no change in level).
Derived numbers only: no footage is read.
"""
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "tools/mvp")]
import model_v07 as m7  # noqa: E402
import run_v07_coach as rc  # noqa: E402
import state_model as sm  # noqa: E402

TOL = 1e-4          # explorer constants are rounded to 5 decimals; 1e-4 = 0.01 percentage points
KEYS = ("choke_arm_position", "rnc_style", "control", "defender_two_on_one", "choking_hand_tucked",
        "opponent_flattened", "chin_tucked")
EXPLORER = {"choke_arm_position": "arm", "rnc_style": "grip", "control": "legs", "defender_two_on_one": "two",
            "choking_hand_tucked": "hand", "opponent_flattened": "flat", "chin_tucked": "chin"}


def state_at(row, t_rel):
    """demo.state_at, copied so this check doesn't need OpenCV (demo.py imports it). Kept identical."""
    st = {k: row.get(k, "") for k in ("choke_arm_position", "control", "defender_two_on_one", "rnc_style_at_L",
                                      "back_context", "chin_tucked", "upper_body",
                                      "opponent_flattened", "choking_hand_tucked")}
    st["rnc_style"] = st.pop("rnc_style_at_L")
    for ch in filter(None, row.get("state_changes", "").split(">")):
        try:
            t, kv = ch.split(":", 1); k, v = kv.split("=", 1)
        except ValueError:
            continue
        if float(t) <= t_rel:
            st[k] = v
    return st


def fit():
    """The model as tools/mvp/demo.py --model v08 and tools/app/export_model.py set it up."""
    rc.setup(lean=True); sm.USE_FATIGUE = False
    rows = sm.load()
    m7.D0.update(m7.round_d0(rows))
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    cards = list(csv.DictReader(open(ROOT / "research/model/priors_v07.csv", encoding="utf-8")))
    return rows, rc.fit_cov(rows, cards)[0]


def cases(rows):
    """(name, state, attacker fatigue 0..1, Python finish) for every position checked."""
    out = []
    fat_i = m7.FEATS.index("fatigue")
    row = next(r for r in rows if r["video_url"] == "pantoja_asakura_r2_b.mp4")
    for el in (1.0, 7.0, 12.0, 16.0, sm.duration(row) - 0.1):       # the replay's own path on a real attempt
        x = m7.x_at(row, el)
        st = {k: state_at(row, el).get(k, "") for k in KEYS}
        out.append((f"replay Pantoja-Asakura at {el:.1f} s", st, float(x[fat_i]), x))
    full = 1.0                                                       # attacker fatigue after s seconds of full squeeze
    deep = {"choke_arm_position": "under_chin", "rnc_style": "figure_four", "control": "body_triangle",
            "defender_two_on_one": "True", "choking_hand_tucked": "True", "opponent_flattened": "False",
            "chin_tucked": "False"}
    unclear = {"choke_arm_position": "under_chin", "rnc_style": "", "control": "", "defender_two_on_one": "",
               "choking_hand_tucked": "", "opponent_flattened": "False", "chin_tucked": ""}
    for name, st in (("deep lock + 2-on-1", deep), ("unclear grip, legs and details", unclear),
                     ("unclear arm", {**deep, "choke_arm_position": ""})):
        for secs in (1.0, 20.0):                                     # long squeeze: same position, 1 s vs 20 s
            fat = 1 - math.exp(-full * secs / sm.FATIGUE_SCALE)
            out.append((f"{name}, {secs:.0f} s of squeeze", st, fat, m7.encode(st, fat, 0.0)))
    return out


def js(cases_):
    html = (ROOT / "docs/explorer/index.html").read_text(encoding="utf-8")
    explorer = re.search(r"const M = \{.*?\};.*?(?=function squeeze)", html, flags=re.S).group(0)
    script = """
const M_app = require(%s), R = require(%s), vm = require("vm");
const box = {}; vm.createContext(box); vm.runInContext(%s + "; this.M = M; this.finish = finish;", box);
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
console.log(JSON.stringify({beta: box.M.beta, out: cases.map(c => [R.finish(M_app, c.st, c.fat), box.finish(c.ex, c.fat)])}));
""" % (json.dumps(str(ROOT / "tools/app/model.json")), json.dumps(str(ROOT / "tools/app/rncv_model.js")), json.dumps(explorer))
    data = json.dumps([{"st": st, "fat": fat, "ex": {EXPLORER[k]: v for k, v in st.items()}} for _, st, fat, _ in cases_])
    r = subprocess.run(["node", "-e", script], input=data, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def main():
    rows, beta = fit()
    bad = []
    app = json.loads((ROOT / "tools/app/model.json").read_text(encoding="utf-8"))
    d_app = max(abs(a - b) for a, b in zip(app["beta"], beta))
    cs = cases(rows)
    res = js(cs)
    d_exp = max(abs(a - b) for a, b in zip(res["beta"], beta))
    print(f"Model numbers vs today's Python fit ({len(rows)} attempts): app max diff {d_app:.1e}, explorer {d_exp:.1e}")
    if d_app > 1e-9 or d_exp > 1e-5:
        bad.append("an exported model is out of date: run tools/app/export_model.py and refresh the explorer")
    import inspect
    body = lambda src: src.split('"""')[-1]                             # state_at after its docstring
    demo_src = (ROOT / "tools/mvp/demo.py").read_text(encoding="utf-8")
    if body(inspect.getsource(state_at)) not in demo_src:
        bad.append("tools/mvp/demo.py state_at changed: update the copy in this check")
    for f in ("tools/mvp/demo.py", "tools/mvp/pipeline_demo.py"):        # no display rule on top of the model
        src = (ROOT / f).read_text(encoding="utf-8")
        if re.search(r"\(1 - target\)|max\(target, shown\)", src):
            bad.append(f"{f} still changes the model's number (HP boost or never-drops rule)")
    print(f"\n{'position':48s} {'Python':>7s} {'replay':>7s} {'app':>7s} {'explorer':>8s}")
    for (name, st, fat, x), (p_app, p_exp) in zip(cs, res["out"]):
        p_py = float(sm.predict(beta, m7.encode(st, fat, 0.0), sample=False))
        p_rp = float(sm.predict(beta, x, sample=False))
        worst = max(abs(p - p_py) for p in (p_rp, p_app, p_exp))
        flag = "" if worst < TOL else "  <-- MISMATCH"
        if flag:
            bad.append(name)
        print(f"{name:48s} {p_py:7.1%} {p_rp:7.1%} {p_app:7.1%} {p_exp:8.1%}{flag}")
    for name in ("deep lock + 2-on-1", "unclear grip, legs and details", "unclear arm"):
        a, b = [float(sm.predict(beta, x, sample=False)) for n, _, _, x in cs if n.startswith(name)]
        print(f"long squeeze, {name}: {a:.2%} at 1 s -> {b:.2%} at 20 s")
        if abs(a - b) > 0.005:
            bad.append(f"long squeeze moves the chance on its own ({name})")
    print("\nALL SCREENS MATCH THE PYTHON MODEL" if not bad else "\nFAILED:\n- " + "\n- ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
