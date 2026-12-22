"""Step 3: analysis. Reads the SQLite DB, writes tables (CSV) and Figures 1-5 to ./out
Run:  python analyze.py
"""
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.metrics import confusion_matrix

from config import DB, OUT_DIR
from metrics import ci95
OUT = Path(OUT_DIR); OUT.mkdir(exist_ok=True)
con = sqlite3.connect(DB)

runs = pd.read_sql("SELECT * FROM runs", con)
long = runs.melt(id_vars=["run_id", "model", "n_per_class", "seed"],
                 value_vars=["acc_familiar", "acc_unseen"],
                 var_name="signer_type", value_name="accuracy")
long["signer_type"] = long.signer_type.str.replace("acc_", "")
long["log_n"] = np.log(long.n_per_class)


# ---- Fig 1 & 2: data description (SQL) ----
img = pd.read_sql("SELECT * FROM images", con)
img.groupby(["cls", "signer"]).size().unstack().plot.bar(figsize=(7, 4), title="Images by class and signer")
plt.tight_layout(); plt.savefig(OUT / "fig1_images_by_class_signer.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
for a, col in zip(ax, ["brightness", "blur", "box_area"]):
    img.boxplot(column=col, by="signer", ax=a); a.set_title(col); a.set_xlabel("")
fig.suptitle(""); plt.tight_layout(); plt.savefig(OUT / "fig2_properties_by_signer.png", dpi=200); plt.close()

# ---- Fig 3: learning curves with 95% CI bands ----
summ = (long.groupby(["model", "signer_type", "n_per_class"]).accuracy
        .agg(mean="mean", ci=ci95).reset_index())
summ.to_csv(OUT / "learning_curve_summary.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, st in zip(ax, ["familiar", "unseen"]):
    for m, g in summ[summ.signer_type == st].groupby("model"):
        a.plot(g.n_per_class, g["mean"], marker="o", label=m)
        a.fill_between(g.n_per_class, g["mean"] - g.ci, g["mean"] + g.ci, alpha=0.2)
    a.set_xscale("log"); a.set_title(f"{st} signers"); a.set_xlabel("images per class"); a.grid(alpha=.3)
ax[0].set_ylabel("accuracy"); ax[0].legend()
plt.tight_layout(); plt.savefig(OUT / "fig3_learning_curves.png", dpi=200); plt.close()

# ---- Fig 4: signer gap (familiar - unseen), paired by run ----
runs["gap"] = runs.acc_familiar - runs.acc_unseen
gap = runs.groupby(["model", "n_per_class"]).gap.agg(mean="mean", ci=ci95).reset_index()
gap.to_csv(OUT / "signer_gap.csv", index=False)
plt.figure(figsize=(6, 4))
for m, g in gap.groupby("model"):
    plt.errorbar(g.n_per_class, g["mean"], yerr=g.ci, marker="o", capsize=3, label=m)
plt.xscale("log"); plt.xlabel("images per class"); plt.ylabel("gap (familiar - unseen)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(OUT / "fig4_signer_gap.png", dpi=200); plt.close()

# ---- Table: regression accuracy ~ log(n), per model x signer type ----
rows = []
for (m, st), g in long.groupby(["model", "signer_type"]):
    fit = smf.ols("accuracy ~ log_n", data=g).fit()
    lo, hi = fit.conf_int().loc["log_n"]
    rows.append(dict(model=m, signer_type=st, slope=fit.params["log_n"], ci_low=lo, ci_high=hi,
                     r2=fit.rsquared, p=fit.pvalues["log_n"],
                     resid_shapiro_p=stats.shapiro(fit.resid).pvalue))
reg = pd.DataFrame(rows)
reg.to_csv(OUT / "regression.csv", index=False)

# ---- Table: gains between consecutive sizes (paired by seed) ----
sizes = sorted(long.n_per_class.unique())
rows = []
for (m, st), g in long.groupby(["model", "signer_type"]):
    piv = g.pivot(index="seed", columns="n_per_class", values="accuracy")
    for a, b in zip(sizes[:-1], sizes[1:]):
        d = (piv[b] - piv[a]).dropna()
        rows.append(dict(model=m, signer_type=st, from_n=a, to_n=b,
                         gain=d.mean(), ci95=ci95(d)))
gains = pd.DataFrame(rows)
gains["flat"] = (gains.gain - gains.ci95) <= 0          # CI includes 0 -> little further gain
gains.to_csv(OUT / "gains_between_sizes.csv", index=False)

# ---- Table: model comparison, paired by (n, seed) ----
piv = long.pivot_table(index=["signer_type", "n_per_class", "seed"], columns="model", values="accuracy")
if {"mobilenetv2", "yolov8"} <= set(piv.columns):
    cmp_ = []
    for (st, n), g in piv.groupby(level=[0, 1]):
        d = (g["mobilenetv2"] - g["yolov8"]).dropna()
        t = stats.ttest_1samp(d, 0) if len(d) > 1 else None
        cmp_.append(dict(signer_type=st, n_per_class=n, mean_diff_mnv2_minus_yolo=d.mean(),
                         ci95=ci95(d), p=t.pvalue if t else np.nan))
    pd.DataFrame(cmp_).to_csv(OUT / "model_comparison.csv", index=False)

# ---- Alternative: power-law fit error = a * n^-b + c ----
def power(n, a, b, c):
    return a * n ** (-b) + c

rows = []
for (m, st), g in summ.groupby(["model", "signer_type"]):
    try:
        p, _ = curve_fit(power, g.n_per_class, 1 - g["mean"], p0=[1, .5, 0.01],
                         bounds=([0, 0, 0], [10, 3, 1]), maxfev=10000)
        rows.append(dict(model=m, signer_type=st, a=p[0], b=p[1], c=p[2]))
    except Exception as e:
        rows.append(dict(model=m, signer_type=st, a=np.nan, b=np.nan, c=np.nan))
pd.DataFrame(rows).to_csv(OUT / "powerlaw_fit.csv", index=False)

# ---- Fig 5: confusion matrices at smallest and largest size ----
pred = pd.read_sql("""SELECT p.*, r.model, r.n_per_class FROM predictions p
                      JOIN runs r USING(run_id)""", con)
classes = sorted(pred.true_cls.unique())
nmin, nmax = min(sizes), max(sizes)
models_ = sorted(pred.model.unique())
fig, ax = plt.subplots(len(models_), 2, figsize=(9, 4 * len(models_)), squeeze=False)
for i, m in enumerate(models_):
    for j, n in enumerate([nmin, nmax]):
        g = pred[(pred.model == m) & (pred.n_per_class == n) & (pred.split == "unseen")]
        cm = confusion_matrix(g.true_cls, g.pred_cls, labels=classes)
        ax[i, j].imshow(cm, cmap="Blues")
        ax[i, j].set_title(f"{m}, n={n} (unseen signer, all seeds)")
        ax[i, j].set_xticks(range(len(classes)), classes, rotation=45)
        ax[i, j].set_yticks(range(len(classes)), classes)
        for (a, b), v in np.ndenumerate(cm):
            ax[i, j].text(b, a, v, ha="center", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "fig5_confusion.png", dpi=200); plt.close()

# ---- Error drivers (SQL join): are misclassified images darker / blurrier? ----
err = pd.read_sql("""SELECT i.brightness, i.blur, i.box_area, i.signer,
                            (p.true_cls != p.pred_cls) AS wrong
                     FROM predictions p JOIN images i USING(image_id)""", con)
err.groupby("wrong")[["brightness", "blur", "box_area"]].mean().to_csv(OUT / "error_drivers.csv")

print(reg.round(4).to_string(index=False))
print("\nDone. Files in ./out")
