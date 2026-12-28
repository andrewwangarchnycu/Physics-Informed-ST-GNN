"""Replace the humidity of faulty stations in the V6 scenes (scripts 18, 20).

Some humidity sensors stay near 99 % while the air warms to 36 C: a dew point of 35 C, which does not occur in
Hsinchu. Others read far too dry or swing by 10-25 C of dew point within a day (CWB monthly means: about 1 C).
A daytime dew point (8-18 h) above 30 C, below 16 C or varying by more than 6 C counts as a fault. New humidity goes
to every scene simulated with a fault, and to all scenes of a station that was above 30 C in any of them (a
saturated sensor is not trusted in other months). Air temperature stays that of the scene's own station.

New humidity: the vapour pressure of the nearest sound station within 3 km, turned into relative humidity at the
scene's own air temperature (vapour content is even over a few km, relative humidity is not). Without a sound
station nearby, the vapour pressure of the CWB monthly means is used.

python 21_fix_station_humidity_v6.py         writes `rh24`, `rh_source` into the scene lists, moves the old results
                                             to sim_before_rh_fix/ and prints the ids for script 18 (--ids)
"""
import importlib.util, json, pickle, shutil
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "outputs/real_simulations_v6"; V4 = OUT.with_name("real_simulations_v4")
s = importlib.util.spec_from_file_location("e13", HERE / "13_build_scenario_epw_v5.py"); e13 = importlib.util.module_from_spec(s); s.loader.exec_module(e13)
LOW, LIMIT, SWING, REACH, DAY = 16.0, 30.0, 6.0, 3000.0, slice(8, 19)
es = lambda t: 6.1094 * np.exp(17.625 * t / (243.04 + t))                      # saturation vapour pressure, hPa
def dew(t, rh): a = np.log(np.asarray(rh) / 100) + 17.625 * t / (243.04 + t); return 243.04 * a / (17.625 - a)
def fault(d): return d.max() > LIMIT or d.min() < LOW or np.ptp(d) > SWING     # d: daytime dew points

iot = pickle.load(open(V4 / "site_iot_v4.pkl", "rb")); sites = pickle.load(open(V4 / "scenarios_v4.pkl", "rb")); cwb = e13.load_cwb_monthly()
pos = {q["scenario_id"]: (q["site_lat"], q["site_lon"]) for q in sites}
def series(kind, st, m):
    i = iot["site_temp_id" if kind == "temp" else "site_rh_id"][st]; x = iot[kind].get(str(i), {}).get(m) if i else None
    return None if x is None else np.asarray(x, float)
def cw(m, k): return np.array([cwb[m][h][k] for h in range(24)], float)
def own_ta(st, m):                                                             # the same choice as script 13
    t = series("temp", st, m); c = cw(m, "ta")
    return np.where(np.isfinite(t) & (t >= 10) & (t <= 48), t, c) if e13._ok(t, 15., 45.) else c
def sound(st, m):
    """Humidity and temperature complete, and no summer month of this station shows a fault."""
    for k in (6, 7, 8):
        t, r = series("temp", st, k), series("rh", st, k)
        if t is None or r is None or not np.isfinite(r[DAY]).any(): 
            if k == m: return False
            continue
        d = dew(t[DAY], np.clip(r[DAY], 1, 100)); d = d[np.isfinite(d)]
        if not d.size or fault(d) or np.nanmean(r[10:17]) > 90: return False
    t, r = series("temp", st, m), series("rh", st, m)
    return bool(np.isfinite(t).all() and np.isfinite(r).all() and e13._ok(t, 15., 45.) and e13._ok(r, 25., 97.))

lists = {n: pickle.load(open(OUT / f"scenarios_{n}.pkl", "rb")) for n in ("design", "nlsc")}
assert not any("rh24" in q for l in lists.values() for q in l), "humidity was already replaced"
S = [q for l in lists.values() for q in l]
def simulated(i): c = np.load(OUT / f"sim/sim_{i:04d}.npz")["climate"]; return dew(c[:, 0], c[:, 1])
own = [(q, simulated(q["scenario_id"])) for q in S if q["station"] is not None]
wet = {q["station"] for q, d in own if d.max() > LIMIT}; bad = wet | {q["station"] for q, d in own if fault(d)}
todo = [q for q, d in own if q["station"] in wet or fault(d)]; source = {}
for q in todo:
    m, st = q["assigned_month"], q["station"]; la, lo = (q["site_lat"], q["site_lon"]) if q["scenario_id"] >= 2000 else pos[st]
    near = sorted((float(np.hypot((a - la) * 111320, (b - lo) * 111320 * np.cos(np.radians(la)))), j) for j, (a, b) in pos.items())
    pick = next(((d, j) for d, j in near if d < REACH and j not in bad and sound(j, m)), None); ta = own_ta(st, m)
    e = es(series("temp", pick[1], m)) * np.clip(series("rh", pick[1], m), 1, 99) if pick else es(cw(m, "ta")) * cw(m, "rh")
    q["rh24"] = np.clip(e / es(ta), 10, 99); q["rh_source"] = f"station {pick[1]} at {pick[0]:.0f} m" if pick else "cwb"
    assert np.isfinite(q["rh24"]).all() and e13._ok(q["rh24"], 25., 97.) and not fault(dew(ta, q["rh24"])[DAY]), q["scenario_id"]
    source[q["scenario_id"]] = q["rh_source"]
for n, l in lists.items():
    f = OUT / f"scenarios_{n}.pkl"; shutil.copy(f, OUT / f"scenarios_{n}_before_rh_fix.pkl")
    with open(f, "wb") as o: pickle.dump(l, o)
old = OUT / "sim_before_rh_fix"; old.mkdir(exist_ok=True)
for q in todo: (OUT / f"sim/sim_{q['scenario_id']:04d}.npz").replace(old / f"sim_{q['scenario_id']:04d}.npz")
(OUT / "humidity_fix_v6.json").write_text(json.dumps(dict(faulty_stations=sorted(bad), saturated_stations=sorted(wet), source=source), indent=1), encoding="utf-8")
print(len(bad), "faulty stations,", len(wet), "of them saturated,", len(todo), "scenes; humidity from a station", sum(v != "cwb" for v in source.values()), "from CWB", sum(v == "cwb" for v in source.values()))
print("noon RH", np.percentile([q["rh24"][13] for q in todo], [0, 25, 50, 75, 100]).round(0)); print("ids", *source)
