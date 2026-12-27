"""Weather of the design day used by the deployed tool and the optimiser -> shared/design_climate.json

June-August : CWB station means (temperature, humidity, wind), as in 13_build_scenario_epw_v5.py.
Other months: monthly means of the regional EPW (no CWB data; outside the training climate).
All months  : sun and sky radiation of the 15th from the regional EPW, as simulated.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from ladybug.epw import EPW
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from shared import mean_direction
s = importlib.util.spec_from_file_location("v4", HERE / "09_run_real_sim_v4.py"); v4 = importlib.util.module_from_spec(s); s.loader.exec_module(v4)
cwb = v4.load_cwb_monthly(); w = EPW(str(next((ROOT / "data/01_raw_epw").glob("*.epw"))))
dt = w.dry_bulb_temperature.datetimes; out = {}
for m in range(1, 13):
    rows = []
    for h in range(24):
        idx = [i for i, d in enumerate(dt) if d.month == m and d.hour == h]; i15 = next(i for i in idx if dt[i].day == 15); c = cwb.get(m, {}).get(h)
        ok = c is not None and all(np.isfinite(c[k]) for k in ("ta", "rh", "ws", "wd")); g = lambda col: float(np.mean([col[i] for i in idx]))
        ta, rh, ws, wd = (c["ta"], c["rh"], max(c["ws"], 0.5), c["wd"]) if ok else (g(w.dry_bulb_temperature), g(w.relative_humidity), g(w.wind_speed), mean_direction([w.wind_direction[i] for i in idx]))
        rows.append(dict(hour=h, ta=round(ta, 2), rh=round(min(rh, 99.0), 1), wind_speed=round(ws, 2), wind_dir=round(wd, 1), ghi=w.global_horizontal_radiation[i15], dni=w.direct_normal_radiation[i15], dhi=w.diffuse_horizontal_radiation[i15], horizontal_ir=w.horizontal_infrared_radiation_intensity[i15]))
    out[m] = dict(source="CWB means + EPW sun" if m in cwb else "EPW means + EPW sun", hours=rows)
(ROOT / "shared/design_climate.json").write_text(json.dumps(dict(wind_dir="degrees the wind comes from", months=out), indent=0), encoding="utf-8")
print({m: (v["source"], round(np.mean([r["wind_speed"] for r in v["hours"][8:19]]), 2)) for m, v in out.items()}, [(r["hour"], r["ta"], r["wind_speed"], r["wind_dir"], r["dni"]) for r in out[7]["hours"][8:19]])
