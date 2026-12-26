"""Robustness tests: conformalized quantile regression, an ablation of severity, and uncertain seasonal climate forecasts.
Run:  python robustness.py [out_dir]     (needs season_conformal.py in the same folder; about two hours on 4 CPU cores)"""
import base64, copy, hashlib, json, os, sys, time, zlib
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import season_conformal as S
OUT = S.OUT; AL = S.AL; MAXY = int(os.environ.get("MAXY", 0)); RHO = (.7, .5); R = {}
log = S.log
CQ = {"CQR": dict(S.PM, objective="quantile"), "CQR, stronger regularisation": dict(S.PS)}

def degrade(d, rho, seed=11):
    """Climate departures as a forecast with correlation rho would give them: f = rho^2 a + rho sqrt(1-rho^2) a', where a' are the departures of another year.
    The analogue year is drawn once per state and year, so the error is shared by the whole state and keeps the joint structure of the variables."""
    k = d.k; india = d.name == "India"; dep = ["ra","td","hd"] if india else [c for c in k.columns if c.endswith("_d")]+["ra","td"]
    rng = np.random.default_rng(seed); q = k.drop_duplicates(["unit","year"])[["unit","state","year"]+dep]; sy = q.drop_duplicates(["state","year"])[["state","year"]].sort_values(["state","year"]).copy()
    sy["ay"] = np.concatenate([[rng.choice(v[v != y]) if (v != y).any() else y for y in v] for _, g in sy.groupby("state") for v in [g.year.to_numpy()]])
    st = q.groupby(["state","year"])[dep].mean(); u = q.set_index(["unit","year"])[dep]; q = q.merge(sy, on=["state","year"])
    a = u.reindex(pd.MultiIndex.from_arrays([q.unit, q.ay])).to_numpy(float); b = st.reindex(pd.MultiIndex.from_arrays([q.state, q.ay])).to_numpy(float); a = np.where(np.isnan(a), b, a)
    f = rho**2*q[dep].to_numpy(float)+rho*np.sqrt(1-rho**2)*a; f = pd.DataFrame(f, columns=dep, index=pd.MultiIndex.from_arrays([q.unit, q.year])); z = k.copy(); z[dep] = f.reindex(pd.MultiIndex.from_arrays([k.unit, k.year])).to_numpy()
    if india: z["rainfall"] = z.rainfall_n*(1+z.ra/100); z["temperature"] = z.temperature_n+z.td; z["humidity"] = z.humidity_n+z.hd
    z["sra"] = z.sy.map(z.drop_duplicates(["unit","year"]).groupby("sy").ra.mean()); return z
def matrices(d, z): return z[d.feats].to_numpy(float), z[d.sig].to_numpy(float)
def stack(d, mats):
    """The data followed by copies of all rows with other climate inputs."""
    n = 1+len(mats); e = copy.copy(d); e.F = np.vstack([d.F]+[m[0] for m in mats]); e.G = np.vstack([d.G]+[m[1] for m in mats])
    for a in ("Y","year","sy","series","unit","crop","ci","sc","sra","td"): setattr(e, a, np.tile(getattr(d, a), n))
    return e
def intervals(mu, sg, r, z, g, te):
    a = np.abs(r); out = {}
    for n, h in (("Standard", S.q_split(a)), ("Robust KL 0.05", S.q_split(a, 1-S.beta_kl(.05))), ("Severity-scaled, average", S.q_season(z, g)*sg[te]), ("Severity-scaled, reliable 80%", S.q_reliable(z, g)*sg[te])): out[n] = (mu[te]-h, mu[te]+h)
    return out
class Box:
    def __init__(s, n): s.n, s.d = n, {}
    def put(s, name, te, lo, hi): a, b = s.d.setdefault(name, (np.full(s.n, np.nan), np.full(s.n, np.nan))); a[te], b[te] = lo, hi
def summary(d, box):
    rows = []
    for n, (lo, hi) in box.d.items():
        ok = ~np.isnan(lo); hit = (d.Y >= lo) & (d.Y <= hi); w = (hi-lo)+(2/AL)*(np.maximum(lo-d.Y, 0)+np.maximum(d.Y-hi, 0)); r = dict(method=n)
        for rg, m in d.RG.items(): m = m & ok; r["cov "+rg], r["fac "+rg], r["score "+rg] = hit[m].mean(), np.exp(np.median((hi-lo)[m])/2), w[m].mean()
        q = pd.DataFrame(dict(c=hit, sy=d.sy, dry=d.dry, nor=d.nor))[ok].groupby("sy").agg(c=("c","mean"), n=("c","size"), dry=("dry","first"), nor=("nor","first")); q = q[q.n >= 20]
        for l, z in (("All", q), ("Drought", q[q.dry]), ("Normal", q[q.nor])): r["s90 "+l] = (z.c >= .9).mean()
        rows.append({k: v if isinstance(v, str) else round(float(v), 4) for k, v in r.items()})
    return rows
def compare(d, box, pairs):
    """Year bootstrap of score ratios and of drought coverage and season-share differences (first minus second)."""
    st = {}
    for n in {x for p in pairs for x in p}:
        lo, hi = box.d[n]; ok = ~np.isnan(lo); hit = ((d.Y >= lo) & (d.Y <= hi)).astype(float); w = (hi-lo)+(2/AL)*(np.maximum(lo-d.Y, 0)+np.maximum(d.Y-hi, 0)); f = pd.DataFrame(dict(y=d.year, sy=d.sy, h=hit, w=w, dry=d.dry))[ok]
        g = f.groupby("y").agg(w=("w","sum"), n=("w","size")); dr = f[f.dry].groupby("y").agg(h=("h","sum"), m=("h","size")); q = f.groupby("sy").agg(c=("h","mean"), n=("h","size"), y=("y","first"), dry=("dry","first")); q = q[(q.n >= 20) & q.dry]; q["good"] = q.c >= .9; sh = q.groupby("y").agg(good=("good","sum"), k=("good","size"))
        st[n] = g.join(dr).join(sh).fillna(0)
    rng = np.random.default_rng(1); out = {}
    for a, b in pairs:
        A, B = st[a], st[b]; f = lambda i: (lambda x, y: [x.w.sum()/y.w.sum(), x.h.sum()/x.m.sum()-y.h.sum()/y.m.sum(), x["good"].sum()/x.k.sum()-y["good"].sum()/y.k.sum()])(A.iloc[i], B.iloc[i]); n = len(A); p = f(np.arange(n)); bs = np.nanpercentile([f(rng.integers(0, n, n)) for _ in range(2000)], [2.5, 97.5], axis=0)
        out[f"{a} vs {b}"] = {k: [round(float(v), 4) for v in (p[j], bs[0, j], bs[1, j])] for j, k in enumerate(("score ratio","drought coverage difference","drought season-share difference"))}
    return out
def cqr(d, use, te, seed, P):
    """Lower and upper 5% quantile models, cross-fitted like the main model, on all inputs of the forecast and of the error model."""
    ty = np.random.default_rng(seed).permutation(np.unique(d.year[use])); IN = np.array_split(ty, min(5, len(ty))); n = len(d.Y); L, U = np.full(n, np.nan), np.full(n, np.nan)
    def fit(tr, ev):
        _, bt = S.base(d, tr); X = np.c_[bt, d.F, d.G]; cf = d.cf+[1+d.F.shape[1]+c for c in d.cs]
        p = [bt[ev]+lgb.train(dict(P, alpha=a), lgb.Dataset(X[tr], (d.Y-bt)[tr], categorical_feature=cf), 300).predict(X[ev]) for a in (AL/2, 1-AL/2)]; L[ev], U[ev] = np.minimum(*p), np.maximum(*p)
    for v in IN: iv = use & np.isin(d.year, v); fit(use & ~np.isin(d.year, v), iv)
    fit(use, te); return L, U
def run(d):
    N = len(d.Y); res = R[d.name] = {}; box = Box(N); FC = {r: matrices(d, degrade(d, r)) for r in RHO}; mats = [FC[r] for r in RHO]; e = stack(d, mats); years = d.years[-MAXY:] if MAXY else d.years
    s0 = d.k.drop_duplicates("sy").sra.to_numpy(); res["forecast check"] = {str(r): round(float(np.corrcoef(s0, degrade(d, r).drop_duplicates("sy").sra)[0, 1]), 3) for r in RHO}; log(d.name, res["forecast check"])
    noweather = [i for i, c in enumerate(d.sig) if c in ("rainfall_n","temp_n","la","lat","lon","lng","ci","si")]; a = copy.copy(d); a.G = d.G[:, noweather]; a.cs = [noweather.index(c) for c in d.cs]; sq = {}
    def skill(name, mu, b, te): q = sq.setdefault(name, np.zeros((3, 2))); [q.__setitem__(i, q[i]+[((d.Y-mu)[te & m]**2).sum(), ((d.Y-b)[te & m]**2).sum()]) for i, m in enumerate((np.ones(N, bool), d.nor, d.dry))]
    for t in years:
        te = d.year == t; tr = ~te; g = d.sy[tr]; use = np.r_[tr, np.zeros(N*len(mats), bool)]; ev = np.r_[te, np.tile(te, len(mats))]
        r, mu, sg, b, _ = S.cross(e, use, ev, int(t)); r1, s1 = r[:N], sg[:N]; z = np.abs(r1[tr])/s1[tr]
        for i, lab in enumerate(["observed"]+[f"calibrated on observed, forecast {x}" for x in RHO]):
            sl = slice(i*N, (i+1)*N); skill(lab, mu[sl], b[sl], te)
            for n, (lo, hi) in intervals(mu[sl], sg[sl], r1[tr], z, g, te).items(): box.put(f"{lab} | {n}", te, lo, hi)
        s2 = np.full(N, np.nan); ty = np.random.default_rng(int(t)).permutation(np.unique(d.year[tr]))
        for v in np.array_split(ty, 5): iv = tr & np.isin(d.year, v); s2[iv] = S.fit_sigma(a, r1, tr & ~np.isin(d.year, v), iv)
        s2[te] = S.fit_sigma(a, r1, tr, te); z2 = np.abs(r1[tr])/s2[tr]
        for n, h in (("Scaled without severity, average", S.q_season(z2, g)*s2[te]), ("Scaled without severity, reliable 80%", S.q_reliable(z2, g)*s2[te])): box.put("observed | "+n, te, mu[:N][te]-h, mu[:N][te]+h)
        for n, P in CQ.items():
            L, U = cqr(d, tr, te, int(t), P); s = np.maximum(L-d.Y, d.Y-U)[tr]
            for l, h in (("split", S.q_split(s)), ("average", S.q_season(s, g)), ("reliable 80%", S.q_reliable(s, g))): lo, hi = L[te]-h, U[te]+h; m = (lo+hi)/2; box.put(f"observed | {n}, {l}", te, np.minimum(lo, m), np.maximum(hi, m))
        for x in RHO:
            f = copy.copy(d); f.F, f.G = FC[x]; r, mu, sg, b, _ = S.cross(f, tr, te, int(t)); lab = f"calibrated on forecasts, forecast {x}"; skill(lab, mu, b, te)
            for n, (lo, hi) in intervals(mu, sg, r[tr], np.abs(r[tr])/sg[tr], g, te).items(): box.put(f"{lab} | {n}", te, lo, hi)
        log(d.name, t)
    res["skill"] = {n: [round(float(1-q[i, 0]/q[i, 1]), 4) if q[i, 1] else None for i in range(3)] for n, q in sq.items()}; res["methods"] = summary(d, box); o = "observed | "
    P = [(o+"Severity-scaled, average", o+f"{n}, {l}") for n in CQ for l in ("split","average")]+[(o+"Severity-scaled, reliable 80%", o+f"{n}, reliable 80%") for n in CQ]+[(o+f"Severity-scaled, {v}", o+f"Scaled without severity, {v}") for v in ("average","reliable 80%")]
    P += [(f"{c} {x} | Severity-scaled, reliable 80%", f"{c} {x} | Robust KL 0.05") for c in ("calibrated on observed, forecast","calibrated on forecasts, forecast") for x in RHO]; res["pairs"] = compare(d, box, P); pd.DataFrame(res["methods"]).to_csv(f"{OUT}/{d.name}_robustness.csv", index=False)
if __name__ == "__main__":
    orig = S.finish
    def finish(k, name, feats, sig, cat_f, cat_s): d = orig(k, name, feats, sig, cat_f, cat_s); d.feats, d.sig = feats, sig; return d
    S.finish = finish
    for make in (S.india, S.usa):
        if os.environ.get("ONLY", make.__name__) != make.__name__: continue
        run(make()); s = base64.b64encode(zlib.compress(json.dumps(R).encode(), 9)).decode(); json.dump(R, open(f"{OUT}/robustness.json", "w"), indent=1)
        print("SHA", list(R)[-1], hashlib.sha256(s.encode()).hexdigest(), len(s), flush=True)
        for i in range(0, len(s), 2000): print("B64", list(R)[-1], i//2000, s[i:i+2000], flush=True)
    log("finished")
