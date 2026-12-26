"""Season-reliable, severity-scaled conformal intervals for crop yields: India and the US Corn Belt.
Run:  python season_conformal.py [out_dir]     (about 30-60 min on 4 CPU cores)
Every year is predicted by models that never saw it. Inputs are public, pinned and verified by SHA-256."""
import hashlib, json, os, sys, time, urllib.request, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "results2"; os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get("DATA_DIR", "data"); os.makedirs(DATA, exist_ok=True)
AL = 0.10; T0 = time.time(); RES = {}; NJ = os.cpu_count()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
SRC = {"india.csv.gz": ("https://raw.githubusercontent.com/ravixalgorithm/agromind/3de749a6938481c0d1d776f4ebe9e6c7def4483f/backend/data/large/agromind_india_large.csv.gz", "65dac2aa9a46b4e275008d1093fb7f8a8b4f3e7358f7fc35b98ff9cf4015207e"),
       "us.csv": ("https://huggingface.co/datasets/notadib/usa-corn-belt-crop-yield/resolve/746447d28a8414a7e76a26e20199604c5ca3fe9c/khaki_multi_crop_yield.csv", "0dbd8d1bc82c48be16e1fef60d0591da26b96fed3b11bd8d215cde2c97c73d13")}
def fetch(n):
    p = os.path.join(DATA, n)
    if not os.path.exists(p): urllib.request.urlretrieve(SRC[n][0], p)
    if not os.environ.get("NO_CHECK"): assert hashlib.sha256(open(p, "rb").read()).hexdigest() == SRC[n][1], "checksum mismatch: "+n
    return p

# ---------------------------------------------------------------- data
class D: pass
def finish(k, name, feats, sig, cat_f, cat_s):
    """Common fields: ly log yield, dc series, unit, state, year, sy state-season, sra state-season rainfall anomaly (%), td local temperature departure."""
    d = D(); k = k.reset_index(drop=True); d.name, d.k = name, k; d.Y, d.year, d.sy, d.series, d.unit = k.ly.values, k.year.values, k.sy.values, k.dc.values, k.unit.values
    d.sra, d.td = k.sra.values, k.td.values; d.F, d.G = k[feats].to_numpy(float), k[sig].to_numpy(float); d.cf, d.cs = [feats.index(c)+1 for c in cat_f], [sig.index(c) for c in cat_s]; d.years = np.unique(d.year)
    d.crop, d.ci = k.crop.values, k.ci.values; d.sc = (k.state+"|"+k.crop).values; d.mid = d.years.mean()
    d.dry, d.nor = d.sra <= -20, (d.sra > -10) & (d.sra < 20)
    d.RG = {"All": np.ones(len(k), bool), "Normal": d.nor, "Mild drought": (d.sra <= -10) & (d.sra > -20), "Drought": d.dry, "Severe drought": d.sra <= -30, "Wet": d.sra >= 20}
    RES[name] = {"n": dict(records=len(k), units=int(k.unit.nunique()), series=int(k.dc.nunique()), state_seasons=int(k.sy.nunique()), years=[int(d.years[0]), int(d.years[-1])], **{r: [int(m.sum()), int(len(np.unique(d.sy[m])))] for r, m in d.RG.items()}, drought_years=int(len(np.unique(d.year[d.dry]))))}; log(name, RES[name]["n"]); return d
def india():
    CR = ["Rice","Maize","Jowar","Bajra","Ragi","Arhar/Tur","Moong(Green Gram)","Urad","Groundnut","Soyabean","Cotton(lint)","Sesamum"]
    k = pd.read_csv(fetch("india.csv.gz"), low_memory=False); k = k[(k.season == "Kharif") & k.crop.isin(CR) & (k.area_ha >= 50) & (k.production > 0)].copy()
    k["unit"] = k.state+"|"+k.district; k["dc"] = k.unit+"|"+k.crop; k["ly"] = np.log(k["yield"]); k = k[k.groupby("dc").year.transform("nunique") >= 10]
    c = k.drop_duplicates(["unit","year"]); k = k.merge(c.groupby("unit")[["rainfall","temperature","humidity"]].mean().add_suffix("_n"), on="unit")
    k["ra"] = 100*(k.rainfall/k.rainfall_n-1); k["td"] = k.temperature-k.temperature_n; k["hd"] = k.humidity-k.humidity_n; k["sy"] = k.state+"|"+k.year.astype(str)
    s = k.drop_duplicates(["unit","year"]).groupby("sy").ra.mean(); k["sra"] = k.sy.map(s); k["ci"] = k.crop.map({c: i for i, c in enumerate(CR)}); k["si"] = k.state.astype("category").cat.codes; k["la"] = np.log(k.area_ha)
    f = ["ra","td","hd","rainfall","temperature","humidity","rainfall_n","temperature_n","la","soil_ph","soil_n_gkg","soil_soc_gkg","soil_clay_pct","soil_sand_pct","soil_cec_cmolkg","lat","lon","ci"]
    return finish(k, "India", f, ["sra","ra","td","hd","rainfall_n","la","lat","lon","ci","si"], ["ci"], ["ci"])
def usa():
    k = pd.read_csv(fetch("us.csv")); W = {}
    P = {"apr": (14,17), "may": (18,21), "jun": (22,26), "jul": (27,30), "aug": (31,35), "sep": (36,39)}; V = {1: "pr", 2: "sr", 4: "tx", 5: "tn", 6: "vp"}
    for v, n in V.items():
        for p, (a, b) in P.items(): W[f"{n}_{p}"] = k[[f"W_{v}_{w}" for w in range(a, b+1)]].mean(axis=1)
    W["rain"] = k[[f"W_1_{w}" for w in range(18, 36)]].mean(axis=1); W["temp"] = k[[f"W_4_{w}" for w in range(18, 36)]].mean(axis=1); W["win"] = k[[f"W_1_{w}" for w in range(1, 14)]].mean(axis=1)
    b = k[["State","County","year","lat","lng"]].copy(); b["unit"] = b.State.astype(str).str.lower()+"|"+b.County.astype(str).str.lower(); b["state"] = b.State.astype(str).str.lower(); w = pd.DataFrame(W)
    for s in ("clay_mean_5-15cm","soc_mean_5-15cm","phh2o_mean_5-15cm","sand_mean_5-15cm","cec_mean_5-15cm","nitrogen_mean_5-15cm"):
        if s in k: b[s.split("_")[0]] = k[s]
    soil = [c for c in b.columns if c in ("clay","soc","phh2o","sand","cec","nitrogen")]; N = w.groupby(b.unit).transform("mean"); A = (w-N).add_suffix("_d")
    b = pd.concat([b, A], axis=1); b["rain_n"], b["temp_n"] = N.rain, N.temp; b["ra"] = 100*(w.rain/N.rain-1); b["td"] = w.temp-N.temp; L = []
    for i, c in enumerate(("corn","soybean")): q = b.copy(); q["crop"], q["ci"], q["yld"] = c, i, pd.to_numeric(k[c+"_yield"], errors="coerce"); L.append(q)
    k = pd.concat(L); k = k[k.yld > 0].drop_duplicates(["unit","crop","year"]).copy(); k["dc"] = k.unit+"|"+k.crop; k["ly"] = np.log(k.yld); k = k[k.groupby("dc").year.transform("nunique") >= 10]
    k["sy"] = k.state+"|"+k.year.astype(str); k["sra"] = k.sy.map(k.drop_duplicates(["unit","year"]).groupby("sy").ra.mean()); k["si"] = k.state.astype("category").cat.codes
    f = [c+"_d" for c in w.columns]+["ra","rain_n","temp_n","lat","lng","ci"]+soil
    return finish(k, "US", f, ["sra","ra","td","pr_jul_d","tx_jul_d","pr_aug_d","tx_aug_d","rain_n","temp_n","lat","lng","ci","si"], ["ci"], ["ci"])

# ---------------------------------------------------------------- forecasting and error-scale models
PM = dict(objective="regression", learning_rate=.03, num_leaves=31, min_child_samples=80, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=NJ, seed=0, deterministic=True, force_row_wise=True)
PS = dict(PM, objective="quantile", alpha=.8, learning_rate=.04, num_leaves=15, min_child_samples=200, feature_fraction=.7)
def base(d, tr):
    """Series median and a shrunken state-by-crop linear trend, both from training rows only."""
    y = pd.Series(d.Y[tr]); b = pd.Series(d.series).map(y.groupby(d.series[tr]).median()); b = b.fillna(pd.Series(d.sc).map(y.groupby(d.sc[tr]).median())).fillna(pd.Series(d.crop).map(y.groupby(d.crop[tr]).median())).to_numpy()
    x = (d.year-d.mid)/10; q = pd.DataFrame(dict(a=x*(d.Y-b), b=x*x))[tr].groupby(d.sc[tr]).sum(); return b, b+x*pd.Series(d.sc).map(q.a/(q.b+20)).fillna(0).to_numpy()
def fit_mu(d, tr, parts=False):
    b, bt = base(d, tr); X = np.c_[bt, d.F]; m = lgb.train(PM, lgb.Dataset(X[tr], np.clip(d.Y-bt, -1.5, 1.5)[tr], categorical_feature=d.cf), 300); mu = bt+m.predict(X); return (mu, b, bt) if parts else mu
def fit_sigma(d, r, a, b):
    """80% quantile of |residual| given season severity, local climate, crop, place and the series' own past error."""
    ar = np.abs(np.nan_to_num(r)); g = pd.Series(ar[a]).groupby(d.series[a]).agg(["sum","size"]); m = ar[a].mean(); v = pd.Series(d.series).map((g["sum"]+5*m)/(g["size"]+5)).fillna(m).to_numpy()
    Z = np.c_[d.G, v]; q = lgb.train(PS, lgb.Dataset(Z[a], ar[a], categorical_feature=d.cs), 150); return np.maximum(q.predict(Z[b]), .02)
def cross(d, use, te, seed, sigma=True, parts=False):
    """Out-of-fold residuals (five folds of years) on `use`, forecasts and scales on `te`."""
    ty = np.random.default_rng(seed).permutation(np.unique(d.year[use])); IN = np.array_split(ty, min(5, len(ty))); r = np.full(len(d.Y), np.nan); sg = r.copy()
    for v in IN: iv = use & np.isin(d.year, v); r[iv] = (d.Y-fit_mu(d, use & ~np.isin(d.year, v)))[iv]
    mu, b, bt = fit_mu(d, use, True)
    if sigma:
        for v in IN: iv = use & np.isin(d.year, v); sg[iv] = fit_sigma(d, r, use & ~np.isin(d.year, v), iv)
        sg[te] = fit_sigma(d, r, use, te)
    return r, mu, sg, b, bt

# ---------------------------------------------------------------- conformal thresholds
def q_split(s, a=AL):
    n = len(s); j = int(np.ceil((n+1)*(1-a)-1e-9)); return np.sort(s)[j-1] if j <= n else np.inf
def q_season(s, g, a=AL):
    u, i, n = np.unique(g, return_inverse=True, return_counts=True); J = len(u); w = 1/(n[i]*(J+1)); o = np.argsort(s); c = np.cumsum(w[o]); p = np.searchsorted(c, 1-a-1e-12); return s[o][p] if p < len(s) else np.inf
def q_reliable(s, g, a=AL, delta=.2):
    """Each season's own (1-a) quantile, then the conformal (1-delta) quantile of those across seasons."""
    o = np.lexsort((s, g)); gg = np.asarray(g)[o]; ss = s[o]; _, st, n = np.unique(gg, return_index=True, return_counts=True); q = ss[st+np.ceil(n*(1-a)-1e-9).astype(int)-1]; return q_split(q, delta)
def beta_kl(rho, t=1-AL):
    lo, hi = t, 1-1e-12; f = lambda b: t*np.log(t/b)+(1-t)*np.log((1-t)/(1-b))
    for _ in range(200): m = (lo+hi)/2; lo, hi = (m, hi) if f(m) < rho else (lo, m)
    return lo
def summarise(d, H, mu, ok):
    E = np.abs(d.Y-mu); rows = []; ss = []
    for n, h in H.items():
        hit = E <= h; w = 2*h+(2/AL)*np.maximum(E-h, 0); r_ = dict(method=n)
        for r, m in d.RG.items(): m = m & ok; r_["cov "+r], r_["fac "+r], r_["score "+r] = hit[m].mean(), np.exp(np.median(h[m])), w[m].mean()
        q = pd.DataFrame(dict(c=hit, sy=d.sy, y=d.year, dry=d.dry, nor=d.nor))[ok].groupby("sy").agg(c=("c","mean"), n=("c","size"), y=("y","first"), dry=("dry","first"), nor=("nor","first")).reset_index(); q = q[q.n >= 20]
        for l, z in (("All", q), ("Drought", q[q.dry]), ("Normal", q[q.nor])): r_.update({"s90 "+l: (z.c >= .9).mean(), "s80 "+l: (z.c >= .8).mean(), "p10 "+l: z.c.quantile(.1)})
        rows.append(r_); ss.append(q.assign(method=n))
    return pd.DataFrame(rows), pd.concat(ss)
def yboot(d, stat, B=2000, seed=1):
    """Bootstrap of calendar years; stat maps row weights to a vector."""
    rng = np.random.default_rng(seed); yi = np.searchsorted(d.years, d.year); out = [stat(np.bincount(rng.integers(0, len(d.years), len(d.years)), minlength=len(d.years))[yi].astype(float)) for _ in range(B)]; return np.nanpercentile(np.array(out), [2.5, 97.5], axis=0).T.tolist()

# ---------------------------------------------------------------- experiments
def main_experiment(d):
    N = len(d.Y); MU, B0, BT, MP = (np.full(N, np.nan) for _ in range(4)); H = {}; HP = {}; LOW = {k: np.full(N, np.nan) for k in ("pre","std","new")}; ess = []; pre = {}
    def put(H, n, te, h): H.setdefault(n, np.full(N, np.nan))[te] = h
    lab = np.where(d.dry, 2, np.where(d.nor, 0, 1))
    for t in d.years:
        te = d.year == t; tr = ~te; r, mu, sg, b, bt = cross(d, tr, te, int(t)); MU[te], B0[te], BT[te] = mu[te], b[te], bt[te]; a = np.abs(r[tr]); g = d.sy[tr]; z = a/sg[tr]
        put(H, "Standard", te, q_split(a)); put(H, "Robust KL 0.05", te, q_split(a, 1-beta_kl(.05))); put(H, "Robust KL 0.2", te, q_split(a, 1-beta_kl(.2)))
        put(H, "Crop-conditional", te, np.array([q_split(a[d.ci[tr] == j]) if (d.ci[tr] == j).any() else np.inf for j in range(d.ci.max()+1)])[d.ci[te]])
        put(H, "Season type, pooled", te, np.array([q_split(a[lab[tr] == l]) for l in range(3)])[lab[te]]); put(H, "Season type, season-weighted", te, np.array([q_season(a[lab[tr] == l], g[lab[tr] == l]) for l in range(3)])[lab[te]])
        put(H, "Season-reliable, unscaled", te, q_reliable(a, g)); put(H, "Severity-scaled, average", te, q_season(z, g)*sg[te])
        put(H, "Severity-scaled, reliable 80%", te, q_reliable(z, g)*sg[te]); put(H, "Severity-scaled, reliable 90%", te, q_reliable(z, g, delta=.1)*sg[te]); put(H, "Severity-scaled, reliable 80%, year blocks", te, q_reliable(z, d.year[tr])*sg[te])
        LOW["std"][te] = mu[te]-q_split(-r[tr]); LOW["new"][te] = mu[te]-q_reliable(-r[tr]/sg[tr], g)*sg[te]
        # a tool built before the shift: trained and calibrated on normal seasons only
        un = tr & d.nor; r2, mu2, _, _, _ = cross(d, un, te, int(t), sigma=False); a2 = np.abs(r2[un]); MP[te] = mu2[te]; put(HP, "Standard", te, q_split(a2)); LOW["pre"][te] = mu2[te]-q_split(-r2[un])
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)); X = np.c_[d.sra, d.F[:, :6]]
        for rg in ("Normal","Drought"):
            q = te & d.RG[rg]
            if q.sum() < 30: continue
            m.fit(np.r_[X[un], X[q]], np.r_[np.zeros(un.sum()), np.ones(q.sum())]); w = np.exp(m.decision_function(X[un]))*un.sum()/q.sum(); wt = np.exp(m.decision_function(X[q]))*un.sum()/q.sum(); o = np.argsort(a2); s = np.r_[a2[o], np.inf]; h = s[np.searchsorted(np.cumsum(w[o]), .9*(w.sum()+wt))]
            ess.append(dict(rg=rg, year=int(t), ess=w.sum()**2/(w**2).sum()/len(w), inf=np.isinf(h).mean(), cov=(np.abs(d.Y-mu2)[q] <= h).mean(), n=int(q.sum())))
        pre[int(t)] = mu2.astype("float32")
    log(d.name, "leave-one-year-out fits done"); ok = np.ones(N, bool); R, SS = summarise(d, H, MU, ok); RP, SP = summarise(d, HP, MP, ok); R.to_csv(f"{OUT}/{d.name}_methods.csv", index=False); SS.to_csv(f"{OUT}/{d.name}_state_seasons.csv", index=False); RES[d.name]["methods"] = R.round(4).to_dict("records"); RES[d.name]["pre"] = RP.round(4).to_dict("records")
    e = pd.DataFrame(ess); RES[d.name]["weighted"] = {rg: {c: round(float(np.average(q[c], weights=q.n)), 4) for c in ("ess","inf","cov")} for rg, q in e.groupby("rg")}
    sk = lambda f, m, w: 1-np.sum(w*m*(d.Y-f)**2)/np.sum(w*m*(d.Y-B0)**2); one = np.ones(N)
    RES[d.name]["skill"] = {r: dict(trend=sk(BT, m, one), model=sk(MU, m, one), pre=sk(MP, m, one), mae_clim=np.abs(d.Y-B0)[m].mean(), mae=np.abs(d.Y-MU)[m].mean(), bias=np.median((d.Y-MU)[m]), bias_pre=np.median((d.Y-MP)[m])) for r, m in d.RG.items()}
    K = ["All","Normal","Drought","Severe drought"]; RES[d.name]["skill_ci"] = dict(zip(K, yboot(d, lambda w: [sk(MU, d.RG[r], w) for r in K])))
    E = np.abs(d.Y-MU); hits = {n: (E <= H[n]).astype(float) for n in H}; hp = (np.abs(d.Y-MP) <= HP["Standard"]).astype(float); av = lambda v, m, w: np.sum(v*m*w)/max(np.sum(m*w), 1e-9)
    ws = lambda n: 2*H[n]+20*np.maximum(E-H[n], 0); A, B_ = ws("Severity-scaled, reliable 80%"), ws("Robust KL 0.05"); S0 = ws("Standard"); S1 = ws("Severity-scaled, average")
    names = ["pre: drought minus normal","Standard: drought minus normal","average: drought minus normal","reliable 80%: drought minus normal","score ratio, reliable 80% / KL 0.05","score ratio, average / Standard","drought coverage, average","drought coverage, reliable 80%"]
    f = lambda w: [av(hp, d.dry, w)-av(hp, d.nor, w), av(hits["Standard"], d.dry, w)-av(hits["Standard"], d.nor, w), av(hits["Severity-scaled, average"], d.dry, w)-av(hits["Severity-scaled, average"], d.nor, w), av(hits["Severity-scaled, reliable 80%"], d.dry, w)-av(hits["Severity-scaled, reliable 80%"], d.nor, w), av(A, one, w)/av(B_, one, w), av(S1, one, w)/av(S0, one, w), av(hits["Severity-scaled, average"], d.dry, w), av(hits["Severity-scaled, reliable 80%"], d.dry, w)]
    RES[d.name]["contrasts"] = {n: [v]+c for n, v, c in zip(names, f(one), yboot(d, f))}
    RES[d.name]["breach"] = {k: {r: float((d.Y < v)[m].mean()) for r, m in d.RG.items()} for k, v in LOW.items()}
    RES[d.name]["crops"] = {c: {k: [round(float((d.Y < LOW[k])[(d.crop == c) & d.RG[r]].mean()), 4) for r in ("Normal","Drought")] for k in ("pre","std","new")} for c in np.unique(d.crop)}
    # hot seasons that were not dry
    warm = pd.Series(d.td).groupby(d.sy).transform("mean").to_numpy(); hot = (warm >= np.quantile(warm, .85)) & (d.sra > -10); RES[d.name]["hot_not_dry"] = dict(n=int(hot.sum()), threshold=float(np.quantile(warm, .85)), pre=float(hp[hot].mean()), **{n: float(hits[n][hot].mean()) for n in ("Standard","Severity-scaled, average","Severity-scaled, reliable 80%")})
    # adaptivity of the scale: coverage and factor by severity class
    ed = [-101,-40,-30,-20,-10,0,10,20,40,500]; RES[d.name]["severity"] = [dict(lo=a, hi=b, n=int(m.sum()), **{n: [round(float(hits[n][m].mean()), 4), round(float(np.exp(np.median(H[n][m]))), 3)] for n in ("Standard","Robust KL 0.05","Severity-scaled, average","Severity-scaled, reliable 80%")}) for a, b in zip(ed, ed[1:]) for m in [(d.sra > a) & (d.sra <= b)] if m.sum() >= 50]
    return pre
def labels_vs_seasons(d, pre, m=50):
    """50 labelled drought outcomes from 1 to 20 past drought state-seasons, for the pre-shift tool."""
    rng = np.random.default_rng(5); rows = []
    for t in d.years:
        te = d.dry & (d.year == t)
        if te.sum() < 30: continue
        r = np.abs(d.Y-pre[int(t)]); U, n = np.unique(d.sy[d.dry & (d.year != t)], return_counts=True); U = U[n >= m]
        for J in (1, 2, 5, 10, 20):
            if len(U) < J: continue
            for _ in range(40):
                ix = np.concatenate([rng.choice(np.where(d.sy == u)[0], m//J, False) for u in rng.choice(U, J, False)]); rows.append(dict(year=int(t), J=J, cov=(r[te] <= q_split(r[ix])).mean()))
        for u in np.unique(d.sy[te]):
            i = np.where(te & (d.sy == u))[0]
            if len(i) >= 80: p = rng.permutation(i); rows.append(dict(year=int(t), J=0, cov=(r[p[50:]] <= q_split(r[p[:50]])).mean()))
    if not rows: return
    q = pd.DataFrame(rows); q.to_csv(f"{OUT}/{d.name}_labels.csv", index=False); RES[d.name]["labels"] = {int(J): dict(mean=v["cov"].mean(), below80=(v["cov"] < .8).mean(), q=[float(x) for x in v["cov"].quantile([.05,.25,.5,.75,.95])], years=int(v.year.nunique())) for J, v in q.groupby("J")}; log(d.name, "labels experiment done")
def forward(d, start):
    """Real-time order: each year is predicted from earlier years only."""
    N = len(d.Y); MU, B0 = np.full(N, np.nan), np.full(N, np.nan); H = {}
    for t in d.years[d.years >= start]:
        te = d.year == t; tr = d.year < t; r, mu, sg, b, _ = cross(d, tr, te, int(t)); MU[te], B0[te] = mu[te], b[te]; a = np.abs(r[tr]); g = d.sy[tr]; z = a/sg[tr]
        for n, h in (("Standard", q_split(a)), ("Robust KL 0.05", q_split(a, 1-beta_kl(.05))), ("Severity-scaled, average", q_season(z, g)*sg[te]), ("Severity-scaled, reliable 80%", q_reliable(z, g)*sg[te])): H.setdefault(n, np.full(N, np.nan))[te] = h
    ok = d.year >= start; R, _ = summarise(d, H, MU, ok); RES[d.name]["forward"] = dict(start=int(start), skill={r: float(1-((d.Y-MU)[m & ok]**2).sum()/((d.Y-B0)[m & ok]**2).sum()) for r, m in d.RG.items()}, n={r: int((m & ok).sum()) for r, m in d.RG.items()}, methods=R.round(4).to_dict("records")); log(d.name, "forward test done")
def leakage(d):
    """The same model scored on held-out records of known seasons and on unseen seasons."""
    rng = np.random.default_rng(3); out = {}
    for des, key in (("records", rng.permutation(len(d.Y)) % 5), ("units", pd.Series(d.unit).map(dict(zip(np.unique(d.unit), rng.permutation(len(np.unique(d.unit))) % 5))).to_numpy()), ("years", pd.Series(d.year).map(dict(zip(d.years, rng.permutation(len(d.years)) % 5))).to_numpy())):
        r = np.zeros(len(d.Y)); b0 = r.copy()
        for f in range(5): tr = key != f; mu, b, _ = fit_mu(d, tr, True); r[~tr] = (d.Y-mu)[~tr]; b0[~tr] = (d.Y-b)[~tr]
        out[des] = dict(rmse=float(np.sqrt((r**2).mean())), q90=float(q_split(np.abs(r))), skill=float(1-(r**2).sum()/(b0**2).sum())); 
        if des == "years": out["coverage in unseen seasons of intervals calibrated on held-out records"] = {k: float((np.abs(r) <= out["records"]["q90"])[m].mean()) for k, m in d.RG.items()}
    RES[d.name]["leakage"] = out; log(d.name, "leakage test done", out)
def bestcrop(d, nrep=10):
    """Which grown crop does best relative to its own median?  Holding out districts against holding out years."""
    k = d.k.assign(rel=np.exp(d.Y-pd.Series(d.Y).groupby(d.series).transform("median"))); w = k.pivot_table(index=["unit","state","year","sy"], columns="ci", values="rel"); w = w[w.notna().sum(1) >= 3].reset_index(); V = w[[c for c in range(d.ci.max()+1)]].to_numpy(float); Gm = ~np.isnan(V); y = np.where(Gm, V, -1).argmax(1)
    c = k.drop_duplicates(["unit","year"]).set_index(["unit","year"]); q = c.loc[list(zip(w.unit, w.year))]; dry = (q.sra <= -20).to_numpy(); nor = ((q.sra > -10) & (q.sra < 20)).to_numpy(); X = {"district": np.c_[q[["ra","td","rainfall","rainfall_n","sra"]], Gm], "state": np.c_[q[["sra"]], q.groupby("sy").rainfall.transform("mean"), Gm]}; rows = []
    for s in range(nrep):
        for des, u in (("districts", w.unit), ("years", w.year)):
            v = np.unique(u); f = u.map(dict(zip(v, np.random.default_rng(s).permutation(len(v)) % 4))).to_numpy()
            for wx, XX in X.items():
                tr = (f != 0) & nor; m = lgb.LGBMClassifier(n_estimators=120, learning_rate=.05, num_leaves=15, verbose=-1, n_jobs=NJ, random_state=s, deterministic=True, force_row_wise=True).fit(XX[tr], y[tr]); P = np.zeros((len(y), Gm.shape[1])); P[:, m.classes_] = m.predict_proba(XX); p = np.where(Gm, P, -1).argmax(1)
                for rg, z in (("Normal", nor), ("Drought", dry)): t = (f == 0) & z; rows.append(dict(design=des, weather=wx, regime=rg, acc=(p == y)[t].mean(), chance=(1/Gm[t].sum(1)).mean()))
    z = pd.DataFrame(rows).groupby(["design","weather","regime"]).agg(acc=("acc","mean"), lo=("acc", lambda x: x.quantile(.05)), hi=("acc", lambda x: x.quantile(.95)), chance=("chance","mean")).round(4).reset_index(); dd = pd.DataFrame(dict(y=y, sy=w.sy, st=w.state, d=dry))[dry | nor]
    def stat(a): t = pd.crosstab(a, dd.y).to_numpy(float); e = t.sum(1, keepdims=True)*t.sum(0)/t.sum(); return ((t-e)**2/e).sum()
    from scipy.stats import chi2
    u = dd.drop_duplicates("sy")[["sy","st","d"]].reset_index(drop=True); rng = np.random.default_rng(0); obs = stat(dd.d.to_numpy()); null = [stat(dd.sy.map(dict(zip(u.sy, u.groupby("st").d.transform(lambda x: rng.permutation(x.to_numpy()))))).to_numpy()) for _ in range(1000)]
    RES[d.name]["bestcrop"] = dict(rows=len(w), grown=float(Gm.sum(1).mean()), table=z.to_dict("records"), p_naive=float(chi2.sf(obs, len(np.unique(dd.y))-1)), p_perm=float((1+np.sum(np.array(null) >= obs))/1001)); log("best crop", RES[d.name]["bestcrop"])
if __name__ == "__main__":
    for make, start in [x for x in ((india, 2010), (usa, 2000)) if os.environ.get("ONLY", x[0].__name__) == x[0].__name__]:
        d = make(); 
        if d.name == "India": bestcrop(d)
        leakage(d); p = main_experiment(d); labels_vs_seasons(d, p); forward(d, start)
    import platform, sklearn
    RES["env"] = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, lightgbm=lgb.__version__, sklearn=sklearn.__version__, seconds=round(time.time()-T0))
    json.dump(RES, open(f"{OUT}/results.json", "w"), indent=1, default=float); import base64, zlib
    s = base64.b64encode(zlib.compress(json.dumps(RES, default=lambda x: round(float(x), 5)).encode(), 9)).decode(); print("SHA", hashlib.sha256(s.encode()).hexdigest(), len(s))
    for i in range(0, len(s), 2000): print("B64", i//2000, s[i:i+2000])
