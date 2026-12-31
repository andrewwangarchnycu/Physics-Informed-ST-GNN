"""Export the real V6 results used by the showcase page (08_showcase/site/{results,design}.json).

Everything on the page is read from these files: scene geometry, graph edges, held-out
predictions, hidden states, relation knock-outs, the design sweep and the NSGA-II fronts.
Held out: 45 NLSC sites plus the V5 test sites whose humidity record is sound (rule of script 21).
Needs 04_training/checkpoints_v6 (best_model.pt, mlp_v6.json) and 07_optimization/outputs/nsga2_route_?_v6.json.
Run from anywhere:  python export_data.py [results|design]
"""
import base64, json, math, pickle, sys, __main__
from pathlib import Path
import h5py, numpy as np, torch
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in ("04_training", "04_training/fair_test", "03_model", "02_graph_construction", "06_deployment", "."):
    sys.path.insert(0, str(REPO / p))
from shared import HourlyClimate, EPWData
__main__.HourlyClimate, __main__.EPWData = HourlyClimate, EPWData
from dataset import UTCIGraphDataset
from urbangraph import UrbanGraph
from fast import make_forward
from geometry_converter import GNNInputBuilder, dynamic_edges_to_torch
from compare_v5_v6 import humidity_fault, physical_mrt

D = REPO / "01_data_generation/outputs/real_simulations_v6"
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
scen = {int(s["scenario_id"]): s for s in pickle.load(open(D / "scenarios_v6.pkl", "rb"))}
H5 = h5py.File(D / "ground_truth_v6.h5", "r")
ck = torch.load(REPO / "04_training/checkpoints_v6/best_model.pt", map_location=dev, weights_only=False)
ds = UTCIGraphDataset(str(D / "ground_truth_v6.h5"), str(D / "scenarios_v6.pkl"), str(D / "epw_data.pkl"), split="test_nlsc", dim_air=9, norm_stats=ck["norm_stats"])
sound = lambda i: not humidity_fault(H5[f"scenarios/{i}/climate"][()])
ds._ids = [int(i) for k in ("test_nlsc", "test_v5") for i in H5[f"splits/{k}_ids"][()] if sound(i)]
MU, SD = ds.norm_stats["utci"]["mean"], ds.norm_stats["utci"]["std"]
SITE_LL = H5["metadata"].attrs["lat_lon"]
RELS = ["shadow", "veg_et", "convective", "semantic", "contiguity"]


def b64(a, dtype):
    return base64.b64encode(np.asarray(a).astype(dtype).tobytes()).decode()


def q10(a):  # tenths / hundredths are plenty for the screen
    return b64(np.round(np.asarray(a) * 100), "<i2")


main = UrbanGraph(hidden_dim=128, n_rgcn_layers=3, lstm_hidden=256, dim_air=9, out_timesteps=11, dropout=0.1).to(dev)
main.load_state_dict(ck["model_state"]); main.eval()


def statics(g):
    s = {}
    for k in ((("object", "semantic", "object")), (("air", "contiguity", "air"))):
        if hasattr(g[k], "edge_index"):
            s[k[1]] = g[k].edge_index.to(dev)
    return s


def predict(m, g, x=None, drop=None):
    dyn = [{r: e for r, e in d.items() if r != drop} for d in g.dynamic_edges]
    st = {r: e for r, e in statics(g).items() if r != drop}
    x = (g["air"].x if x is None else x).to(dev)
    with torch.no_grad():
        return make_forward(m)(g["object"].x.to(dev), x, dyn, st, g.env_seq.to(dev), g.time_seq.to(dev)).cpu().numpy() * SD + MU


def est_x(g, sid):
    """Replace simulated MRT with the estimate the design tool makes from geometry, sun and sky (shared/mrt_physics.py)."""
    s = H5[f"scenarios/{sid}"]; x = g["air"].x.clone(); st = ds.norm_stats["mrt"]
    x[:, :, 1] = torch.from_numpy(((physical_mrt(s, scen[sid], int(s.attrs["assigned_month"]), SITE_LL) - st["mean"]) / st["std"]).astype(np.float32))
    return x


def score(p, y):
    p, y = np.concatenate([a.ravel() for a in p]), np.concatenate([a.ravel() for a in y])
    e = p - y
    return dict(R2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), RMSE=float(np.sqrt((e ** 2).mean())), MAE=float(abs(e).mean()), bias=float(e.mean()), n=int(e.size))


def save(name, o):
    (HERE / "site").mkdir(exist_ok=True)
    p = HERE / "site" / name
    json.dump(o, open(p, "w"), separators=(",", ":"))
    print(name, "MB", p.stat().st_size / 1e6)


def results():
    """Held-out predictions, graphs, hidden states and the region atlas."""
    out = {"hours": ds.sim_hours}
    ids = ds._ids
    G = [ds.get(i) for i in range(len(ids))]
    Y = [g["air"].y.numpy() * SD + MU for g in G]
    P = [predict(main, g) for g in G]
    XE = [est_x(g, s) for g, s in zip(G, ids)]
    PE = [predict(main, g, x) for g, x in zip(G, XE)]
    ev = out["eval"] = {"main": score(P, Y), "main_on_estimated_mrt": score(PE, Y)}
    out["n_sites"] = len(ids); out["within_half"] = float((abs(np.concatenate([(a - b).ravel() for a, b in zip(P, Y)])) < .5).mean())
    print(json.dumps(ev, indent=1), flush=True)

    # relation knock-out: remove one edge type at inference, measure what moves
    ko = {}
    for r in RELS:
        Q = [predict(main, g, drop=r) for g in G]
        ko[r] = dict(RMSE=score(Q, Y)["RMSE"], shift=float(np.concatenate([abs(a - b).ravel() for a, b in zip(Q, P)]).mean()))
    out["knockout"] = ko
    print("knockout", ko, flush=True)

    # validation: density scatter, hourly error, per-scene error, stress classes
    p, y = np.concatenate([a.ravel() for a in P]), np.concatenate([a.ravel() for a in Y])
    lo, hi, nb = 22.0, 58.0, 72
    h, _, _ = np.histogram2d(y, p, bins=nb, range=[[lo, hi]] * 2)
    out["density"] = dict(lo=lo, hi=hi, n=nb, inside=int(h.sum()), c=b64(h.ravel(), "<u4"))
    he, ed = np.histogram(p - y, bins=60, range=(-3, 3))
    out["residual_hist"] = dict(lo=-3, hi=3, c=he.tolist(), n=int(p.size))
    out["hourly"] = [score([a[:, t] for a in P], [a[:, t] for a in Y]) for t in range(11)]
    out["scenes"] = sorted([dict(id=int(s), rmse=score([a], [b])["RMSE"], bias=float((a - b).mean()), n=int(a.shape[0]), bldg=len(scen[s]["buildings"]), tree=len(scen[s]["trees"])) for s, a, b in zip(ids, P, Y)], key=lambda d: d["rmse"])
    cl = lambda v: np.digitize(v, [26, 32, 38, 46])
    out["class_acc"] = float((cl(p) == cl(y)).mean())
    out["bench"] = json.load(open(REPO / "04_training/checkpoints_v6/mlp_v6.json"))
    hist = json.load(open(REPO / "04_training/checkpoints_v6/training_history.json"))
    print("hist", type(hist).__name__, list(hist)[:8] if isinstance(hist, dict) else hist[0])
    out["history"] = hist


    def geometry(sid, pad=70):
        s = scen[sid]; win = box(-pad, -pad, pad, pad); B = []
        for b in s["buildings"]:
            f = b["footprint"].simplify(0.4)
            if f.intersects(win):
                B.append(dict(p=[[round(x, 1), round(y, 1)] for x, y in f.exterior.coords[:-1]], h=round(float(b["height"]), 1), i=s["buildings"].index(b)))
        T = [[round(float(t["pos"][0]), 1), round(float(t["pos"][1]), 1), round(float(t["height"]), 1), round(float(t["radius"]), 1)] for t in s["trees"]]
        return B, T


    def export_scene(sid):
        k = ids.index(sid); g = G[k]; s = H5[f"scenarios/{sid}"]; B, T = geometry(sid)
        with h5py.File(D / "dynamic_edge_cache.h5") as c:
            sh, ve = c[f"scenarios/{sid}/shadow_src"][()], c[f"scenarios/{sid}/veg_src"][()]
        nobj = g["object"].x.shape[0]
        d = dict(id=sid, month=int(s.attrs["assigned_month"]), n=int(P[k].shape[0]), nobj=nobj, nb=len(scen[sid]["buildings"]), buildings=B, trees=T, rmse=score([P[k]], [Y[k]])["RMSE"],
                 pos=q10(g["air"].pos.numpy()), utci=q10(P[k].T), truth=q10(Y[k].T), shadow=b64(sh, "<i2"), veg=b64(ve, "<i2"),
                 knn=b64(g[("air", "contiguity", "air")].edge_index.numpy() - nobj, "<u2"))
        d["counts"] = {r: [int(len(e[r][0])) if r in e else 0 for e in g.dynamic_edges] for r in RELS[:3]}
        d["counts"]["semantic"], d["counts"]["contiguity"] = nobj * (nobj - 1), int(g[("air", "contiguity", "air")].edge_index.shape[1])
        d["feat"] = {f: q10(s[f][()]) for f in ("ta", "mrt", "va", "rh", "svf", "building_height", "tree_height")}
        d["feat"]["in_shadow"] = q10(s["shade"][()])      # the geometric flag the model reads
        d["wind"] = [float(v) for v in s["climate"][:, 3]]      # degrees, where it comes from
        d["feat"]["ts"] = b64(np.round(g["air"].x[:, :, 8].numpy().T * 100), "<i2")
        # receptive field: |d UTCI(target, 14:00) / d every input|, per node
        x = g["air"].x.clone().to(dev).requires_grad_(True); o = g["object"].x.clone().to(dev).requires_grad_(True)
        pos = g["air"].pos.numpy(); tgt = int(np.argmin(((pos - np.median(pos, 0)) ** 2).sum(1)))
        torch.backends.cudnn.enabled = False
        make_forward(main)(o, x, g.dynamic_edges, statics(g), g.env_seq.to(dev), g.time_seq.to(dev))[tgt, 6].backward()
        torch.backends.cudnn.enabled = True
        ga = x.grad.abs().sum((1, 2)).cpu().numpy(); go = o.grad.abs().sum(1).cpu().numpy(); mx = max(ga.max(), go.max())
        d["target"] = tgt; d["reach_air"] = b64(np.round(ga / mx * 60000), "<u2"); d["reach_obj"] = [round(float(v / mx), 5) for v in go]
        d["reach_self"] = float(ga[tgt] / (ga.sum() + go.sum()))
        # state of every air node after 0,1,2,3 rounds, first principal component at 14:00
        with torch.no_grad():
            h = torch.cat([main.obj_encoder(g["object"].x.to(dev)), main.air_encoder(g["air"].x[:, 6].to(dev))]); e = main._merge_edges(g.dynamic_edges[6], statics(g), h.shape[0], dev); L = [h]
            for lay in main.rgcn.layers: h = lay(h, e); L.append(h)
        d["layers"] = []
        for h in L:
            a = h[nobj:].cpu().numpy(); a = a - a.mean(0); c = np.linalg.svd(a, full_matrices=False)[2][0]; v = a @ c
            if np.corrcoef(v, P[k][:, 6])[0, 1] < 0: v = -v
            r = np.argsort(np.argsort(v)) / (len(v) - 1); d.setdefault("contrast", []).append(float(abs(np.diff(r[g[("air", "contiguity", "air")].edge_index.numpy() - nobj], axis=0)).mean())); d["layers"].append(b64(np.round(r * 255), "u1"))
        return d


    rank = [s["id"] for s in out["scenes"]]
    SHOW = int(sys.argv[sys.argv.index("--site") + 1]) if "--site" in sys.argv else 2296
    trio = [rank[2], rank[len(rank) // 2], rank[-1]]
    out["showcase"] = export_scene(SHOW)
    out["trio"] = [export_scene(i) for i in trio]
    # surface temperature is normalised from the air-temperature statistics in dataset.py (mean + 5, std x 1.2)
    out["ts_scale"] = [ds.norm_stats["ta"]["mean"] + 5.0, ds.norm_stats["ta"]["std"] * 1.2]
    print("trio", trio, "showcase rank", rank.index(SHOW), out["showcase"]["rmse"], "self", out["showcase"]["reach_self"], flush=True)

    # latent space: final LSTM state (256-d) of every held-out air node
    grab = {}
    hook = main.lstm.register_forward_hook(lambda m, i, o: grab.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1].detach().cpu().numpy()))
    Z = []
    for g in G: predict(main, g); Z.append(grab["h"])
    hook.remove()
    Z = np.concatenate(Z); sidx = np.concatenate([[i] * len(a) for i, a in enumerate(P)])
    Zc = Z - Z.mean(0); _, S, V = np.linalg.svd(Zc, full_matrices=False); X = Zc @ V[:3].T
    from sklearn.cluster import KMeans
    km = KMeans(6, n_init=4, random_state=0).fit(Zc @ V[:12].T); mean = np.concatenate([a.mean(1) for a in P])
    order = np.argsort([mean[km.labels_ == c].mean() for c in range(6)]); lab = np.argsort(order)[km.labels_]
    fe = lambda f: np.concatenate([np.atleast_2d(H5[f"scenarios/{s}/{f}"][()]).mean(0) for s in ids])      # noqa: day means
    pick = np.random.permutation(len(X))[:5000]; q = np.abs(X).max()
    cf = {f: fe(f) for f in ("svf", "shade", "building_height", "tree_height")}
    out["latent"] = dict(n=len(pick), total=len(X), var=[float(v) for v in (S ** 2 / (S ** 2).sum())[:3]], xyz=b64(np.round(X[pick] / q * 32000), "<i2"), utci=q10(mean[pick]), svf=q10(cf["svf"][pick]), shade=q10(cf["shade"][pick]), scene=b64(sidx[pick], "u1"), cluster=b64(lab[pick], "u1"),
        clusters=[dict(n=int((lab == c).sum()), utci=float(mean[lab == c].mean()), scenes=int(len(set(sidx[lab == c]))), **{k: float(v[lab == c].mean()) for k, v in cf.items()}) for c in range(6)])
    print("latent", out["latent"]["var"], out["latent"]["clusters"], flush=True)

    # atlas: 139k OSM building centroids + every real site used (training, validation and sound test sites)
    R = pickle.load(open(REPO / "data/osm/.region_cache_23p95_120p55_25p10_121p30.pkl", "rb"))
    c = np.array([b.bounds for b in R["bpolys"]]); c = np.c_[(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2]
    W, E, So, N = 120.55, 121.30, 23.95, 25.10
    u = np.c_[(c[:, 0] - W) / (E - W), (c[:, 1] - So) / (N - So)]; u = u[((u >= 0) & (u <= 1)).all(1)]
    cell, cnt = np.unique(np.floor(u * [300, 512]).astype(int), axis=0, return_counts=True)
    out["atlas"] = dict(w=300, h=512, cells=b64(cell, "<u2"), cnt=b64(np.minimum(cnt, 65535), "<u2"), nb=len(c), sites=[])
    spl = {int(i): k for k in ("train", "val") for i in H5[f"splits/{k}_ids"][()] if i >= 2000} | {i: "test" for i in ids}
    for i in spl:
        s = scen[i]
        ut = H5[f"scenarios/{i}/utci"][()]
        out["atlas"]["sites"].append([round((float(s["site_lon"]) - W) / (E - W), 4), round((float(s["site_lat"]) - So) / (N - So), 4), round(float(ut[6].mean()), 1), "train val test".split().index(spl[i])])
    save("results.json", out)


def design():
    """Parameter sweep through the design tool's own input builder, plus the NSGA-II fronts found with V6."""
    out = {}
    # design space
    epw = pickle.load(open(REPO / "01_data_generation/outputs/raw_simulations/epw_data.pkl", "rb"))      # the tool's weather file
    B = GNNInputBuilder(ds.norm_stats, epw, dim_air=9, feature_version=6); env, tim = (x.to(dev) for x in B.weather_sequence(7)); SITE = [[-40, -40], [40, -40], [40, 40], [-40, 40]]  # centred on 0, as in training


    def field(buildings, trees, res=4.0):
        gi = B.build(dict(site_boundary=SITE, buildings=buildings, trees=trees, sensor_resolution=res))
        t = lambda a: torch.from_numpy(a).to(dev)
        with torch.no_grad():
            u = make_forward(main)(t(gi["obj_feat"]), t(gi["air_feat"]), dynamic_edges_to_torch(gi["dynamic_edges"], dev), {k: t(v) for k, v in gi["static_edges"].items()}, env, tim).cpu().numpy() * SD + MU
        return gi["sensor_pts"], u


    def rect(x, y, w, d, fl): x, y = x - 40, y - 40; return dict(footprint=[[x, y], [x + w, y], [x + w, y + d], [x, y + d]], height=fl * 4.5, floor_count=fl, arcade_depth=0.0)


    LAY = {  # equal footprint area (1536 m2, coverage 0.24)
        "Towers": [(12, 12, 16, 24), (52, 12, 16, 24), (12, 44, 16, 24), (52, 44, 16, 24)],
        "Slabs": [(16, 14, 48, 16), (16, 50, 48, 16)],
        "Court": [(14, 14, 52, 9), (14, 57, 52, 9), (14, 23, 9, 33.3), (57, 23, 9, 33.3)],
    }
    FL = [2, 4, 6, 8, 10, 12]; TR = [0, 12, 24, 36, 48]
    rng = np.random.default_rng(3)
    sweep = dict(floors=FL, trees=TR, layouts={})
    for name, L in LAY.items():
        free = [(x, y) for x in np.arange(5, 79, 7.0) for y in np.arange(5, 79, 7.0) if not any(a - 3 < x < a + w + 3 and b - 3 < y < b + d + 3 for a, b, w, d in L)]
        free = [free[i] for i in rng.permutation(len(free))]
        print(name, "area", sum(w * d for _, _, w, d in L), "tree spots", len(free))
        tr = [dict(x=float(x) - 40, y=float(y) - 40, radius=3.2, height=8.0) for x, y in free]
        rec = dict(rects=[(x - 40, y - 40, w, d) for x, y, w, d in L], trees=[[round(t["x"], 1), round(t["y"], 1)] for t in tr[: TR[-1]]], cells=[])
        for f in FL:
            for n in TR:
                pt, b = field([rect(*r, f) for r in L], tr[:n])
                rec["pos"] = q10(pt); rec["n"] = len(pt)
                rec["cells"].append(dict(f=f, t=n, ntree=min(n, len(tr)), far=round(f * 1536 / 6400, 2), canopy=round(min(n, len(tr)) * math.pi * 3.2 ** 2 / 6400, 4), est=round(float(b.mean()), 3), est14=round(float(b[:, 6].mean()), 3), day=b64(np.round(b.T[[0, 2, 4, 6, 8, 10]] * 100), "<i2")))
        sweep["layouts"][name] = rec
        M = lambda k: np.array([c[k] for c in rec["cells"]]).reshape(len(FL), len(TR), -1)
        print(M("est")[..., 0].round(2), flush=True)
    out["sweep"] = sweep

    out["nsga"] = {}
    for r in "ABC":
        d = json.load(open(REPO / f"07_optimization/outputs/nsga2_route_{r}_v6.json", encoding="utf-8"))
        out["nsga"][r] = dict(way=d["route_waypoints"], pop=d["pop_size"], gen=d["n_gen"], sec=d["total_wall_time_s"], hist=[[h["best_utci"], h["best_green"], h["best_walkway_exposure"], h["pareto_count"]] for h in d["history"]],
            front=[dict(u=q["mean_utci"], g=q["green_ratio"], w=q["walkway_exposure"], far=q["far"], bcr=q["bcr"], b=[[round(b[k], 1) for k in ("cx", "cy", "w", "d", "rot", "floors")] for b in q["design"]["buildings"]], t=[[round(t[k], 1) for k in ("x", "y", "radius", "height")] for t in q["design"]["trees"]]) for q in d["final_pareto"]])
        F = out["nsga"][r]["front"]; print(r, len(F), "u", min(f["u"] for f in F), max(f["u"] for f in F), "g", min(f["g"] for f in F), max(f["g"] for f in F), "far", min(f["far"] for f in F), max(f["far"] for f in F), "w", min(f["w"] for f in F), max(f["w"] for f in F))
    save("design.json", out)


if __name__ == "__main__":
    # python export_data.py [results|design] [--site ID]   (no name: both)
    for name in [a for a in sys.argv[1:] if a in ("results", "design")] or ["results", "design"]:
        {"results": results, "design": design}[name]()
