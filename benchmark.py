"""Controlled benchmark: conformal crop sets when the climate of the inputs shifts.
Run:  python benchmark.py [out_dir]     (about five minutes on two CPU cores)
The input is downloaded from a pinned public copy and verified by SHA-256.
Outputs: benchmark_runs.csv, benchmark_diag.csv and benchmark.json in out_dir."""
import hashlib, io, json, os, sys, time, urllib.request, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "results"
os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get("DATA_DIR", "data"); os.makedirs(DATA, exist_ok=True)
G = "https://raw.githubusercontent.com/"
SRC = {
 "bench.csv": (G+"Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv", "808e1d84a544647f")}
def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p): urllib.request.urlretrieve(SRC[name][0], p)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h.startswith(SRC[name][1]), f"checksum mismatch: {name}"
    return pd.read_csv(p)
ECO = """crop,TMIN,TOPMN,TOPMX,TMAX,RMIN,ROPMN,ROPMX,RMAX
rice,10,20,30,36,1000,1500,2000,4000
maize,10,18,33,47,400,600,1200,1800
chickpea,7,15,29,35,300,600,1000,1800
kidneybeans,7,16,25,32,300,500,2000,4300
pigeonpeas,10,18,38,45,400,600,1500,4000
mothbeans,13,24,32,45,400,500,900,2500
mungbean,8,21,36,40,500,650,900,1250
blackgram,8,22,35,40,530,650,900,2430
lentil,5,15,29,32,250,600,1000,2500
pomegranate,8,23,32,40,400,900,1200,4200
banana,12,23,33,42,650,1200,3600,5000
mango,8,24,30,48,300,600,1500,2600
grapes,10,18,30,38,400,700,850,1200
watermelon,15,20,35,40,400,500,700,1800
muskmelon,9,18,30,35,900,1000,1300,2500
apple,8,14,27,33,500,700,2500,3200
orange,13,20,30,38,450,1200,2000,2700
papaya,12,21,30,44,1000,1500,2500,3000
coconut,14,22,34,38,650,1200,2400,4000
cotton,15,22,36,42,450,750,1200,1500
jute,13,20,37,45,900,1500,3000,3600
coffee,10,14,28,34,750,1400,2300,4200"""
ALPHA = 0.10
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
RES = {}

# ---------------------------------------------------------------- conformal
def q_split(s, a=ALPHA):
    n = len(s); k = int(np.ceil((n+1)*(1-a)-1e-9))
    return np.sort(s)[k-1] if 1 <= k <= n else (np.inf if k > n else -np.inf)
def q_weighted(s, w, wt, a=ALPHA):
    """One threshold per test point: weighted quantile with mass wt at +inf."""
    o = np.argsort(s); s = np.r_[s[o], np.inf]; c = np.cumsum(w[o])
    need = (1-a)*(c[-1]+wt)
    return s[np.searchsorted(c, need, side="left")]
def beta_kl(rho, a=ALPHA):
    """Nominal level whose worst case over a KL ball of radius rho is 1-a."""
    t = 1-a; lo, hi = t, 1-1e-12
    kl = lambda b: t*np.log(t/b)+(1-t)*np.log((1-t)/(1-b))
    for _ in range(200):
        m = (lo+hi)/2; lo, hi = (m, hi) if kl(m) < rho else (lo, m)
    return lo
def q_group(s, g, a=ALPHA):
    """Season-weighted quantile: each group has mass 1/(J+1), +inf has 1/(J+1)."""
    u, inv, n = np.unique(g, return_inverse=True, return_counts=True); J = len(u)
    w = 1/(n[inv]*(J+1)); o = np.argsort(s); c = np.cumsum(w[o])
    i = np.searchsorted(c, 1-a-1e-12); return s[o][i] if i < len(s) else np.inf
def density_ratio(Xc, Xt):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.r_[Xc, Xt], np.r_[np.zeros(len(Xc)), np.ones(len(Xt))])
    f = lambda X: np.exp(m.decision_function(X))*len(Xc)/len(Xt)
    wc, wt = f(Xc), f(Xt); return wc, wt, wc.sum()**2/(wc**2).sum()/len(wc)

# ---------------------------------------------------------------- 1. benchmark
def magnus(T): return np.exp(17.27*T/(T+237.3))
def shift(X, dT, dR):
    Z = X.copy(); Z[:, 3] += dT; Z[:, 4] = np.clip(X[:, 4]*magnus(X[:, 3])/magnus(X[:, 3]+dT), 5, 100); Z[:, 6] *= 1+dR/100
    return Z
def trap(v, a, b, c, d): return np.clip(np.minimum((v-a)/(b-a), (d-v)/(d-c)), 0, 1)
def scores(P, lam=.01, kreg=3):
    o = np.argsort(-P, 1, kind="stable"); r = np.argsort(o, 1, kind="stable"); cs = np.take_along_axis(np.cumsum(np.take_along_axis(P, o, 1), 1), r, 1)
    return {"LAC": 1-P, "APS": cs, "RAPS": cs+lam*np.maximum(r+1-kreg, 0)}, r
def cset(S, h, r, name):
    C = S <= (h if np.ndim(h) == 0 else np.asarray(h).reshape((-1, 1) if np.ndim(h) == 1 else np.shape(h)))
    return C if name == "LAC" else C | (r == 0)
def benchmark(nsplit=20):
    b = load("bench.csv"); eco = pd.read_csv(io.StringIO(ECO)).set_index("crop")
    names = sorted(b.label.unique()); K = len(names); X = b[["N","P","K","temperature","humidity","ph","rainfall"]].to_numpy(float)
    y = b.label.map({c: i for i, c in enumerate(names)}).to_numpy(); E = eco.loc[names].to_numpy(float)
    suit = lambda X: np.stack([trap(X[:, 3], *E[k, :4])*trap(12*X[:, 6], *E[k, 4:]) for k in range(K)], 1)
    S0 = suit(X); own = np.arange(len(y))
    RES["eco_check"] = dict(rain_viable=float((trap(12*X[:,6],*E[y,4:].T)>0).mean()), temp_viable=float((trap(X[:,3],*E[y,:4].T)>0).mean()))
    def relabel(Z, kap):
        S1 = suit(Z); head = (E[:, 2][None]-Z[:, 3][:, None]); best = np.lexsort((np.arange(K)[None].repeat(len(y),0), -head, -S1), axis=1)[:, 0]
        ch = (S1[own, y] < kap*S0[own, y]) & (S1[own, best] > S1[own, y]); return np.where(ch, best, y)
    sc = [(0,0),(1,-5),(1.5,-10),(2,-15),(2.5,-20),(3,-25),(4,-40)]; rows = []; diag = []
    for s in range(nsplit):
        rng = np.random.default_rng(s); f = np.empty(len(y), int)
        for k in range(K):
            p = rng.permutation(np.where(y == k)[0]); f[p[:50]] = 0; f[p[50:75]] = 1; f[p[75:]] = 2
        tr, ca, te = (f == 0), (f == 1), (f == 2)
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=.05, num_leaves=31, verbose=-1, random_state=s, n_jobs=-1, deterministic=True, force_row_wise=True).fit(X[tr], y[tr])
        ref = RandomForestClassifier(500, min_samples_leaf=3, random_state=s, n_jobs=-1).fit(X[~te], y[~te])
        Pc = m.predict_proba(X[ca]); Sc, _ = scores(Pc); yc = y[ca]; ic = np.arange(ca.sum())
        for dT, dR in sc:
            Zt, Zc = shift(X[te], dT, dR), shift(X[ca], dT, dR); Pt = m.predict_proba(Zt); St, rt = scores(Pt); Scs, _ = scores(m.predict_proba(Zc)); Pref = ref.predict_proba(Zt)
            wc, wt, ess = density_ratio(X[ca], Zt)
            for kap in ((.5, .25, .75) if (dT, dR) in ((2,-15),(4,-40)) else (.5,)):
                Ya = relabel(shift(X, dT, dR), kap); yt, ycs = Ya[te], Ya[ca]; it = np.arange(te.sum())
                diag.append(dict(split=s, dT=dT, dR=dR, kappa=kap, change=(yt != y[te]).mean(), ess=ess, top=Pt.max(1).mean(), acc=(Pt.argmax(1) == yt).mean(), tv_cond=1-Pref[it, yt].mean(), tv_cond0=1-Pref[it, y[te]].mean()))
                for nm in ("LAC","APS","RAPS"):
                    c0, c1 = Sc[nm][ic, yc], Scs[nm][ic, ycs]; T = {}
                    T["Standard"] = q_split(c0); T["Weighted"] = q_weighted(c0, wc, wt)
                    for rho in (.05, .2):
                        b_ = beta_kl(rho); T[f"Robust KL {rho}"] = q_split(c0, 1-b_)
                    T["Class-conditional"] = np.array([q_split(c0[yc == k]) for k in range(K)])[None].repeat(te.sum(), 0)
                    T["Recalibrated m=50"] = [q_split(c1[rng.choice(len(c1), 50, False)]) for _ in range(5)]
                    T["Recalibrated all"] = q_split(c1)
                    a_t = ALPHA; ha = np.empty(te.sum())
                    for i in rng.permutation(te.sum()):
                        ha[i] = np.inf if a_t <= 0 else (-np.inf if a_t >= 1 else q_split(c0, a_t)); hit = cset(St[nm][i:i+1], ha[i], rt[i:i+1], nm)[0, yt[i]]; a_t += .01*(ALPHA-(not hit))
                    T["Adaptive online"] = ha
                    for meth, h in T.items():
                        for hh in (h if isinstance(h, list) else [h]):
                            C = cset(St[nm], hh, rt, nm); L = C.sum(1)
                            rows.append(dict(split=s, dT=dT, dR=dR, kappa=kap, score=nm, method=meth, cov=C[it, yt].mean(), cov_ref=(C*Pref).sum(1).mean(), size=L.mean(), empty=(L == 0).mean(), full=(L == K).mean()))
        if s % 5 == 4: log("benchmark split", s+1)
    d = pd.DataFrame(rows).groupby(["split","dT","dR","kappa","score","method"], as_index=False).mean(); g = pd.DataFrame(diag)
    d.to_csv(f"{OUT}/benchmark_runs.csv", index=False); g.to_csv(f"{OUT}/benchmark_diag.csv", index=False)

if __name__ == "__main__":
    benchmark()
    import platform, sklearn
    RES["env"] = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, lightgbm=lgb.__version__, sklearn=sklearn.__version__, seconds=round(time.time()-T0))
    b = pd.read_csv(f"{OUT}/benchmark_runs.csv"); print(b[(b.kappa == .5) & (b.dT == 2)].groupby(["score","method"])[["cov","cov_ref","size","empty"]].mean().round(3).to_string())
    json.dump(RES, open(f"{OUT}/benchmark.json", "w"), indent=1)
