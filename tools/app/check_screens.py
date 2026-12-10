"""One check that the three screens show the tested model's finish chance (issue #4) and the same HP floor (issue #5).

    python -I tools/app/check_screens.py          (needs node on the PATH)

For the same position it compares:
  - Python: the finish model v0.8b (research/model), fitted on all labeled attempts, as export_model.py does
  - replay: tools/mvp/demo.py's own code path (demo.state_at + model_v07.x_at + state_model.predict)
  - browser app: tools/app/rncv_model.js with tools/app/model.json
  - explorer: the finish() function and constants inside docs/explorer/index.html
It also checks that model.json and the explorer carry today's Python numbers, and that neither replay script adds a
display rule on top of the model (the HP boost and the never-drops rule were removed in #4).
HP floor (#5, display only): the shown HP never drops below 5 before a finish, may go to 0 at a finish, and after an
escape follows the model's recovery as before. A long full squeeze (it reaches the floor), an escape and a finish are
run through each screen's own HP code: the replay's (state_model.consciousness_trace + tools/mvp/hp_display.py), the
app's (RNCV.HP + RNCV.hpShown) and the explorer's (its whole page script, run with a stand-in for the page).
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
import v08b_labels  # noqa: E402

TOL = 1e-4          # explorer constants are rounded to 5 decimals; 1e-4 = 0.01 percentage points
KEYS = ("choke_arm_position", "rnc_style", "control", "defender_two_on_one", "choking_hand_tucked",
        "opponent_flattened", "chin_tucked")
EXPLORER = {"choke_arm_position": "arm", "rnc_style": "grip", "control": "legs", "defender_two_on_one": "two",
            "choking_hand_tucked": "hand", "opponent_flattened": "flat", "chin_tucked": "chin"}


def state_at(row, t_rel):
    """demo.state_at, copied so this check doesn't need OpenCV (demo.py imports it). Kept identical."""
    st = {k: row.get(k, "") for k in ("choke_arm_position", "control", "defender_two_on_one", "rnc_style_at_L",
                                      "back_context", "chin_tucked", "upper_body",
                                      "opponent_flattened", "choking_hand_tucked", "forearm_placement",
                                      "squeeze_direction", "second_hand_on_traps")}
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
    sm.load = v08b_labels.load                 # the 116-attempt v0.8b snapshot the app, explorer and replay use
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


FLOOR = 0.05                          # the rule, restated here on purpose: shown = HP if finished, else max(5, HP)


def rule(raw, finished=False):
    return raw if finished else max(FLOOR, raw)


SQUEEZE_ROW = {"video_time_start": "0", "video_time_end": "15", "choke_arm_position": "under_chin",
               "rnc_style_at_L": "figure_four", "control": "two_hooks", "defender_two_on_one": "False",
               "choking_hand_tucked": "True", "opponent_flattened": "False", "chin_tucked": "False", "state_changes": ""}
APP_ST = {k: SQUEEZE_ROW[k] for k in KEYS if k != "rnc_style"} | {"rnc_style": "figure_four"}

JS_HP = """
const M = require(%s), R = require(%s), vm = require("vm"), fs = require("fs");
// app: 15 s of full squeeze, then 12 s of rest after an escape, 0.1 s steps (as tools/app/index.html drives RNCV.HP)
const hp = new R.HP(M), app = [];
for (let i = 0; i <= 150; i++) { const raw = hp.step(%s, 0.1, i * 0.1); app.push([raw, R.hpShown(raw)]); }
const rec = [];
for (let i = 1; i <= 120; i++) { const raw = hp.rest(0.1, 15 + i * 0.1); rec.push([raw, R.hpShown(raw)]); }
// explorer: the whole page script with a stand-in page; the textbook preset (a full squeeze) runs to the choke-out
const html = fs.readFileSync(%s, "utf8");
const code = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const el = () => new Proxy(function () {}, { get: (o, k) => (k in o ? o[k] : (o[k] = k === "textContent" ? "" : el())),
                                           set: (o, k, v) => { o[k] = v; return true; }, apply: () => el() });
const els = {};
const box = { document: { getElementById: id => (els[id] = els[id] || el()), createElement: () => el() },
              requestAnimationFrame: () => 0, Math, JSON, Set, Number, String, Object, Array };
vm.createContext(box);
vm.runInContext(code + `
; load(PRESETS.find(p => p.id === "textbook")); const ex = [];
while (out === null && t < DUR) { stepSim(DT); renderNow(); drawChart();
  ex.push([t, hpNow(), out !== null, document.getElementById("hp").textContent, document.getElementById("empty").style.display,
           hpChart(hist[hist.length - 1])]); }
this.res = { ex, floor: HP_FLOOR };`, box);
console.log(JSON.stringify({ app, rec, floor: R.HP_FLOOR, ex: box.res.ex, ex_floor: box.res.floor }));
"""


def hp_floor_check(bad):
    """Issue #5: the three screens' HP, after the floor, against the model's HP (Python) and the rule above."""
    import hp_display as hd
    tr = sm.consciousness_trace(SQUEEZE_ROW, ramp_in=sm.LANDMARK)       # the replay's call (tools/mvp/demo.py)
    py = [c / 100 for _, c, *_ in tr]
    _, _, B0, D0 = tr[-1]
    G = sm.CONSCIOUSNESS                                                # the replay's recovering(t) after an escape
    py_rec = [max(0.0, 1 - (B0 * math.exp(-dt / G["blood_recovery_secs"]) + D0 * math.exp(-dt / G["fatigue_recovery_secs"]))
                  / G["secs_to_out"]) for dt in (0.1 * i for i in range(1, 121))]
    script = JS_HP % (json.dumps(str(ROOT / "tools/app/model.json")), json.dumps(str(ROOT / "tools/app/rncv_model.js")),
                      json.dumps(APP_ST), json.dumps(str(ROOT / "docs/explorer/index.html")))
    r = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    if not hd.HP_FLOOR == r["floor"] == r["ex_floor"] == FLOOR:
        bad.append(f"HP floor differs: replay {hd.HP_FLOOR}, app {r['floor']}, explorer {r['ex_floor']}, rule {FLOOR}")
    # replay, before a finish: what demo.py and pipeline_demo.py draw
    rp = [hd.hp_shown(x) for x in py]
    rp_rec = [hd.hp_shown(x) for x in py_rec]
    app_raw, app_shown = zip(*r["app"])
    rec_raw, rec_shown = zip(*r["rec"])
    lines = [("replay, squeeze", py, rp), ("replay, after escape", py_rec, rp_rec),
             ("app, squeeze", app_raw, app_shown), ("app, after escape", rec_raw, rec_shown)]
    for name, raw, shown in lines:
        if any(abs(sh - rule(x)) > 1e-12 for x, sh in zip(raw, shown)):
            bad.append(f"HP floor: {name} doesn't follow the rule")
        if min(shown) < FLOOR - 1e-12:
            bad.append(f"HP floor: {name} shows HP below 5 before a finish")
    if max(abs(a - b) for a, b in zip(py, app_raw)) > 1e-6:
        bad.append("HP: the app's HP during a squeeze differs from the Python model")
    if max(abs(a - b) for a, b in zip(py_rec, rec_raw)) > 0.01:                         # app steps, replay uses exp()
        bad.append("HP: the app's recovery after an escape differs from the replay's")
    secs_floor = 0.1 * sum(x < FLOOR for x in py)
    if secs_floor < 2:
        bad.append("HP floor: the long squeeze no longer reaches the floor (check case is too short)")
    if not (py_rec[0] < FLOOR and rp_rec[0] == FLOOR and py_rec[-1] > FLOOR and rp_rec[-1] == py_rec[-1]):
        bad.append("HP floor: after an escape HP should show 5, then follow the model's recovery")
    if not (hd.hp_shown(0.0, True) == 0.0 and hd.hp_shown(0.0) == FLOOR and hd.on_empty(0.0) and not hd.on_empty(0.0, True)):
        bad.append("HP floor: tools/mvp/hp_display.py should allow 0 only at a finish")
    # explorer: number on screen, "running on empty" label, chart line
    ex = r["ex"]
    before = [e for e in ex if not e[2]]
    fin = [e for e in ex if e[2]]
    if any(int(e[3]) < 5 for e in before) or any(e[5] < FLOOR - 1e-12 for e in before):
        bad.append("HP floor: the explorer shows HP below 5 before the choke-out")
    held = [e for e in before if e[1] < FLOOR]
    if not held or any(int(e[3]) != 5 or e[4] != "inline" for e in held):
        bad.append("HP floor: the explorer should show 5 and 'running on empty' while its HP is past empty")
    if not fin or int(fin[-1][3]) != 0 or fin[-1][5] != 0:
        bad.append("HP floor: the explorer should show 0 at the choke-out")
    if fin and abs(fin[-1][0] - 0.1 * next(i for i, x in enumerate(py) if x <= 0)) > 0.2:
        bad.append("HP: the explorer's choke-out time differs from the Python model")
    # the replay scripts must draw the floored HP, not the raw one
    for f, needles in (("tools/mvp/demo.py", ("hp_shown(air, finished)", "air=hp_draw", "hp_draw, secs", "empty=empty")),
                       ("tools/mvp/pipeline_demo.py", ("hp_shown(air)", "0.0 if finished", "on_empty(air)")),
                       ("tools/app/index.html", ("RNCV.hpShown(hp.hp)", "RNCV.HP_FLOOR", "done ? 0", "labeledFinish(t)"))):
        src = (ROOT / f).read_text(encoding="utf-8")
        if not all(n in src for n in needles):
            bad.append(f"HP floor: {f} no longer draws the floored HP")
    print(f"\nHP floor (5): long full squeeze, model HP past empty for {secs_floor:.1f} s")
    print(f"  replay  shows {min(rp):.0%} at the lowest; after escape {rp_rec[0]:.0%} -> {rp_rec[-1]:.0%} (model {py_rec[-1]:.0%})")
    print(f"  app     shows {min(app_shown):.0%} at the lowest; after escape {rec_shown[0]:.0%} -> {rec_shown[-1]:.0%}")
    print(f"  explorer shows {min(int(e[3]) for e in before)} at the lowest before the choke-out ({len(held)} steps held at 5), "
          f"{fin[-1][3] if fin else '?'} at the choke-out ({fin[-1][0] if fin else float('nan'):.2f} s)")


def main():
    rows, beta = fit()
    bad = []
    app = json.loads((ROOT / "tools/app/model.json").read_text(encoding="utf-8"))
    d_app = max(abs(a - b) for a, b in zip(app["beta"], beta))
    cs = cases(rows)
    res = js(cs)
    d_exp = max(abs(a - b) for a, b in zip(res["beta"], beta))
    print(f"Model numbers vs the v0.8b Python fit ({len(rows)} attempts): app max diff {d_app:.1e}, explorer {d_exp:.1e}")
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
    hp_floor_check(bad)
    print("\nALL SCREENS MATCH THE PYTHON MODEL" if not bad else "\nFAILED:\n- " + "\n- ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
