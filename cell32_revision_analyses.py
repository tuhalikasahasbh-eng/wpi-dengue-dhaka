# ===================== 32. REVISION ANALYSES (supervisor review, 19 Dec 2026) =====================
# Needs only dhaka_multimodal_monthly.csv (written by the earlier cells). No Earth Engine, CPU only (~3 min).
# Produces: season-partialled correlations, NB robustness (VIF, residual autocorrelation, no-AR/no-year,
# leave-2023-out, distributed lag), deseasonalised S1-S2 agreement, pass counts, forward-chaining
# validation with equal tuning budgets (Ridge, RF, XGBoost, MLP, NB) with count-scale and peak errors,
# a new workflow figure and a two-panel revision figure.
import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm, matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr, norm, wilcoxon
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.linear_model import Ridge; from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor; from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from matplotlib.patches import FancyBboxPatch
warnings.filterwarnings("ignore")
CSV = globals().get("REV_CSV", "/content/outputs/data/dhaka_multimodal_monthly.csv")
OUTR = globals().get("REV_OUT", "/content/outputs/revision"); os.makedirs(OUTR, exist_ok=True)
d = pd.read_csv(CSV); m = d.month.values
for j in (1, 2):
    d[f"s{j}"] = np.sin(2*np.pi*j*m/12); d[f"c{j}"] = np.cos(2*np.pi*j*m/12)
HARM = ["s1", "c1", "s2", "c2"]
log = {}

# ---- A. pass counts per month ----
log["Nm_median"], log["Nm_min"], log["Nm_max"] = d.n_scenes.median(), d.n_scenes.min(), d.n_scenes.max()
log["Nm_lt3_months"] = d.loc[d.n_scenes < 3, ["year", "month"]].values.tolist()
d.groupby("year").n_scenes.agg(["sum", "mean", "min", "max"]).to_csv(f"{OUTR}/passes_per_year.csv")

# ---- B. correlations: raw, rainfall-partial, season-partial, season+rainfall-partial (rank based) ----
rows = []
for k in range(4):
    df = pd.concat([d.cases, d.wpi.shift(k).rename("w"), d.rain_mm.shift(k).rename("r"), d[HARM]], axis=1).dropna()
    rk = df.rank()
    res = lambda y, c: sm.OLS(rk[y], sm.add_constant(rk[c])).fit().resid
    raw = spearmanr(df.cases, df.w)
    pr = pearsonr(res("cases", ["r"]), res("w", ["r"]))
    ps = pearsonr(res("cases", HARM), res("w", HARM))
    pb = pearsonr(res("cases", ["r"] + HARM), res("w", ["r"] + HARM))
    rows.append(dict(lag=k, n=len(df), rho=raw[0], p_rho=raw[1], partial_rain=pr[0], p_rain=pr[1],
                     partial_season=ps[0], p_season=ps[1], partial_season_rain=pb[0], p_season_rain=pb[1]))
CORR = pd.DataFrame(rows); CORR.round(3).to_csv(f"{OUTR}/correlations.csv", index=False); print(CORR.round(3))

# ---- C. negative binomial robustness ----
for v in ["wpi", "rain_mm", "temp_c", "rh"]:
    for k in range(3): d[f"{v}_l{k}"] = d[v].shift(k)
d["lc1"] = np.log1p(d.cases.shift(1))
dd = d[d.cases.notna() & d.lc1.notna()].copy()
NOSCALE = set(HARM + ["lc1"])
def nb(df, cols, year=True):
    X = df[cols].copy()
    for c in cols:
        if c not in NOSCALE: X[c] = X[c] / (df[c].quantile(.75) - df[c].quantile(.25))
    if year: X = pd.concat([X, pd.get_dummies(df.year, prefix="y", drop_first=True).astype(float)], axis=1)
    return sm.NegativeBinomial(df.cases, sm.add_constant(X)).fit(disp=0, maxiter=1000)
CLIM = ["rain_mm_l1", "temp_c_l1", "rh_l1"]
specs = [("Full model (lag 1, AR, year effects)", dd, ["wpi_l1"] + CLIM + HARM + ["lc1"], True),
         ("Without year effects", dd, ["wpi_l1"] + CLIM + HARM + ["lc1"], False),
         ("Without AR term", dd, ["wpi_l1"] + CLIM + HARM, True),
         ("Without AR term and year effects", dd, ["wpi_l1"] + CLIM + HARM, False),
         ("Leave 2023 out", dd[dd.year != 2023], ["wpi_l1"] + CLIM + HARM + ["lc1"], True)]
NB = []
for name, df, cols, yr in specs:
    r = nb(df, cols, yr); ci = np.exp(r.conf_int().loc["wpi_l1"]).values
    NB.append(dict(spec=name, n=len(df), IRR=np.exp(r.params["wpi_l1"]), lo=ci[0], hi=ci[1], p=r.pvalues["wpi_l1"], AIC=r.aic))
    if name.startswith("Full"):
        full = r; log["IRR_lc1"] = np.exp(r.params["lc1"])
        mu = r.predict(); a = r.params["alpha"]; pres = (df.cases - mu) / np.sqrt(mu + a * mu**2)
        lb = acorr_ljungbox(pres, lags=[1, 6]); log["LB_p_lag1"], log["LB_p_lag6"] = lb.lb_pvalue.values
log["AIC_base"] = nb(dd, CLIM + HARM + ["lc1"], True).aic
dd2 = dd.dropna(subset=["wpi_l2", "rain_mm_l2"])
cols = ["wpi_l0", "wpi_l1", "wpi_l2", "rain_mm_l0", "rain_mm_l1", "rain_mm_l2", "temp_c_l1", "rh_l1"] + HARM + ["lc1"]
r = nb(dd2, cols, True); b = r.params[["wpi_l0", "wpi_l1", "wpi_l2"]]; V = r.cov_params().loc[b.index, b.index].values
s, se = b.sum(), np.sqrt(V.sum())
NB.append(dict(spec="Distributed lag 0-2 (cumulative)", n=len(dd2), IRR=np.exp(s), lo=np.exp(s-1.96*se), hi=np.exp(s+1.96*se), p=2*(1-norm.cdf(abs(s/se))), AIC=r.aic))
NBT = pd.DataFrame(NB); NBT.round(3).to_csv(f"{OUTR}/nb_robustness.csv", index=False); print(NBT.round(3))
Xv = sm.add_constant(dd[["wpi_l1"] + CLIM + HARM + ["lc1"]])
VIF = {c: vif(Xv.values, i) for i, c in enumerate(Xv.columns) if c != "const"}
pd.Series(VIF).round(1).to_csv(f"{OUTR}/vif.csv"); print("VIF", {k: round(v, 1) for k, v in VIF.items()}); print(log)

# ---- D. Sentinel-1 vs Sentinel-2: raw, deseasonalised, monsoon only ----
for v in ["wpi", "s2_water"]: d[v + "_a"] = d[v] - d.groupby("month")[v].transform("mean")
c = d[d.clear_frac >= 0.5]
S12 = dict(n=len(c), r_raw=pearsonr(c.wpi, c.s2_water)[0], r_deseason=pearsonr(c.wpi_a, c.s2_water_a)[0],
           p_deseason=pearsonr(c.wpi_a, c.s2_water_a)[1], n_monsoon=int(c.monsoon.sum()),
           r_monsoon=pearsonr(c[c.monsoon].wpi, c[c.monsoon].s2_water)[0], p_monsoon=pearsonr(c[c.monsoon].wpi, c[c.monsoon].s2_water)[1],
           ratio=c.wpi.mean() / c.s2_water.mean())
pd.Series(S12).round(3).to_csv(f"{OUTR}/s1_s2_agreement.csv"); print(S12)

# ---- E. forward-chaining validation, 1-month gap, equal tuning budget (8 settings per model) ----
d["y"] = np.log1p(d.cases)
for k in (1, 2, 3): d[f"wpi_f{k}"] = d.wpi.shift(k)
for k in (1, 2): d[f"rain_f{k}"] = d.rain_mm.shift(k)
d["temp_f1"], d["rh_f1"], d["pwa_f1"] = d.temp_c.shift(1), d.rh.shift(1), d.pwa_km2.shift(1)
D = d.dropna(subset=["y", "lc1"]).reset_index(drop=True)
FC = ["s1", "c1", "lc1", "rain_f1", "rain_f2", "temp_f1", "rh_f1"]; FW = ["wpi_f1", "wpi_f2", "wpi_f3", "pwa_f1"]
G = {"Ridge": [dict(alpha=a) for a in (0.01, 0.1, 0.3, 1, 3, 10, 30, 100)],
     "RF": [dict(n_estimators=300, max_depth=md, min_samples_leaf=ml, random_state=0) for md in (2, 3, 5, None) for ml in (1, 3)],
     "XGB": [dict(n_estimators=n, max_depth=md, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0) for n in (100, 300) for md in (1, 2, 3, 4)],
     "MLP": [dict(hidden_layer_sizes=(h,), alpha=a, max_iter=3000) for h in (8, 16) for a in (0.01, 0.1, 1, 10)]}
CLS = {"Ridge": Ridge, "RF": RandomForestRegressor, "XGB": XGBRegressor, "MLP": MLPRegressor}
def fp(name, p, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    if name == "MLP":   # five seeds, averaged
        return np.mean([MLPRegressor(**p, random_state=s).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte)) for s in range(5)], 0)
    return CLS[name](**p).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
def nbp(tr, te, cols):
    r = sm.NegativeBinomial(tr.cases, sm.add_constant(tr[cols])).fit(disp=0, maxiter=1000)
    return np.log1p(r.predict(sm.add_constant(te[cols], has_constant="add")))
P = []
for ty in (2023, 2024, 2025):
    te = D[D.year == ty]; tr = D[D.year < ty].iloc[:-1]           # 1-month gap before the test year
    nv = max(3, int(round(len(tr) * 0.25))); itr, iva = tr.iloc[:-nv], tr.iloc[-nv:]   # inner (time-ordered) validation
    add = lambda mdl, fs, p: P.append(pd.DataFrame(dict(model=mdl, fs=fs, year=ty, month=te.month.values, y=te.y.values, p=p)))
    for fs, cols in (("clim", FC), ("+WPI", FC + FW)):
        for name, g in G.items():
            sc = [np.sqrt(np.mean((fp(name, p, itr[cols], itr.y, iva[cols]) - iva.y)**2)) for p in g]
            add(name, fs, fp(name, g[int(np.argmin(sc))], tr[cols], tr.y, te[cols]))
        add("NB", fs, nbp(tr, te, ["s1", "c1", "lc1", "rain_f1", "temp_f1", "rh_f1"] + (["wpi_f1"] if fs == "+WPI" else [])))
    add("Naive", "-", te.lc1.values)
    add("Linear", "-", fp("Ridge", dict(alpha=1e-6), tr[["s1", "c1", "lc1"]], tr.y, te[["s1", "c1", "lc1"]]))
P = pd.concat(P); P.to_csv(f"{OUTR}/forward_preds.csv", index=False)
def summ(g):
    pk = [abs(np.expm1(h.p.values[h.y.values.argmax()]) - np.expm1(h.y.values.max())) / np.expm1(h.y.values.max()) * 100 for _, h in g.groupby("year")]
    return pd.Series(dict(RMSE_log=np.sqrt(np.mean((g.y - g.p)**2)), MAE_cases=np.mean(abs(np.expm1(g.y) - np.expm1(g.p))), Peak_err_pct=np.mean(pk), n=len(g)))
FCS = P.groupby(["model", "fs"]).apply(summ)
for name in ["Ridge", "RF", "XGB", "MLP", "NB"]:
    a = P[(P.model == name) & (P.fs == "clim")]; b = P[(P.model == name) & (P.fs == "+WPI")]
    FCS.loc[(name, "+WPI"), "p_vs_clim"] = wilcoxon((a.y - a.p)**2, (b.y - b.p)**2).pvalue
FCS.round(3).to_csv(f"{OUTR}/forward_summary.csv"); print(FCS.round(3))

# ---- F. figures ----
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
w = 0.2; x = np.arange(4)
for i, (col, lab) in enumerate([("rho", "Raw"), ("partial_rain", "Rainfall removed"), ("partial_season", "Season removed"), ("partial_season_rain", "Season + rainfall removed")]):
    ax[0].bar(x + (i - 1.5) * w, CORR[col], w, label=lab)
ax[0].axhline(0, c="k", lw=0.6); ax[0].set_xticks(x); ax[0].set_xlabel("Lag of WPI (months)"); ax[0].set_ylabel("Correlation with admissions")
ax[0].legend(fontsize=6, frameon=False, loc="upper right", ncol=1); ax[0].set_ylim(-0.6, 1.25); ax[0].set_title("(a)", loc="left")
dates = pd.to_datetime(dict(year=P[P.model == "Naive"].year, month=P[P.model == "Naive"].month, day=1))
obs = np.expm1(P[P.model == "Naive"].y.values)
ax[1].plot(dates, obs, "k-o", ms=2.5, lw=1.2, label="Observed")
for (mdl, fs, lab, st) in [("Linear", "-", "Linear (season + past cases)", "-"), ("XGB", "+WPI", "XGBoost + WPI", "--"), ("NB", "+WPI", "Neg. binomial + WPI", ":")]:
    q = P[(P.model == mdl) & (P.fs == fs)]; ax[1].plot(dates.values, np.expm1(q.p.values), st, lw=1.1, label=lab)
ax[1].set_ylabel("Monthly admissions"); ax[1].legend(fontsize=6, frameon=False, loc="upper right"); ax[1].set_title("(b)", loc="left")
ax[1].set_ylim(0, max(obs) * 1.6)
import matplotlib.dates as mdates; ax[1].xaxis.set_major_locator(mdates.YearLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout(); plt.savefig(f"{OUTR}/fig5_association_forecast.png", dpi=300, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
def box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=0.6))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=7.2)
for i, t in enumerate(["Sentinel-1 SAR (VV)", "Sentinel-2 MNDWI", "JRC water (mask)", "CHIRPS rainfall", "ERA5-Land T, RH", "WorldPop", "DGHS dengue (compiled)"]):
    box(0.1, 4.95 - i * 0.74, 2.1, 0.45, t, "#deebf7")
box(2.9, 4.1, 2.0, 1.0, "Speckle filter\nthreshold + dry-season\nchange detection", "#fee6ce")
box(5.5, 4.1, 2.0, 1.0, "Wet-pass index (WPI)\nPWA, pass counts\n100 m maps", "#c7e9c0")
box(8.0, 4.1, 1.9, 1.0, "Verification\nS1 vs S2 (raw and\ndeseasonalised), thresholds", "#fdd0a2")
box(2.9, 2.35, 2.0, 1.0, "Monthly aggregation\n(2019-2025)\nharmonised table", "#fee6ce")
box(5.5, 2.35, 2.0, 1.0, "Season-partial corr.\nNB + robustness checks\nXGBoost / RF + SHAP", "#c7e9c0")
box(8.0, 2.35, 1.9, 1.0, "Gi* hotspots\nexposed population", "#fdd0a2")
box(2.9, 0.6, 2.0, 1.0, "Monthly WPI maps\n(84 x 270 x 179)\n+ climate sequences", "#fee6ce")
box(5.5, 0.6, 2.0, 1.0, "Exploratory deep learning\n2D-CNN + 1D-CNN fusion,\nbackbones, CNN+(Bi)LSTM", "#c7e9c0")
box(8.0, 0.6, 1.9, 1.0, "LOYO + forward-chaining\nvalidation, ablation,\nequal tuning budgets", "#fdd0a2")
for (x1, y1, x2, y2) in [(2.25, 4.6, 2.85, 4.6), (2.25, 2.85, 2.85, 2.85), (4.95, 4.6, 5.45, 4.6), (7.55, 4.6, 7.95, 4.6),
                         (4.95, 2.85, 5.45, 2.85), (7.55, 2.85, 7.95, 2.85), (4.95, 1.1, 5.45, 1.1), (7.55, 1.1, 7.95, 1.1),
                         (3.9, 4.05, 3.9, 3.4), (6.5, 4.05, 6.5, 3.4), (3.9, 2.3, 3.9, 1.65)]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8))
plt.savefig(f"{OUTR}/fig1_workflow_qpain.png", dpi=300, bbox_inches="tight"); plt.close()
pd.Series(log).to_csv(f"{OUTR}/misc.csv")

# ---- G. QPAIN Fig. 3: hotspot map (cell 11) and S1-S2 scatter (cell 18) side by side ----
import matplotlib.image as mpimg
FIGDIR = globals().get("REV_FIGDIR", "/content/outputs/figures")
pa, pb = f"{FIGDIR}/fig9_hotspots.png", f"{FIGDIR}/fig8_s1_s2_agreement.png"
if os.path.exists(pa) and os.path.exists(pb):
    a, b = mpimg.imread(pa), mpimg.imread(pb)
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.5), gridspec_kw=dict(width_ratios=[a.shape[1]/a.shape[0], b.shape[1]/b.shape[0]]))
    for x, im, t in zip(ax, [a, b], ["(a)", "(b)"]):
        x.imshow(im); x.axis("off"); x.set_title(t, loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(f"{OUTR}/fig3_hot_s1s2.png", dpi=250, bbox_inches="tight"); plt.close()
else:
    print("Fig. 3 skipped: run cells 11 and 18 first")
print("CELL 32 DONE: results in", OUTR)
