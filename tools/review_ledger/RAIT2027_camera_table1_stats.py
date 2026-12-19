"""Per-seed statistics for RAIT2027 Table I (Qwen2.5-0.5B group-size sweep).

Input : argv[1] (default /content/groupsize_zvf_sweep.json; 3 seeds per G)
Output: argv[2] (default /content/table1_stats.json), printed summary
Run on Colab: colab new -s rait-stats; colab upload ...; colab exec -s rait-stats -f this.py
"""

import json
import sys

import numpy as np
from scipy import stats

SRC = sys.argv[1] if len(sys.argv) > 1 else "/content/groupsize_zvf_sweep.json"
DST = sys.argv[2] if len(sys.argv) > 2 else "/content/table1_stats.json"
d = json.load(open(SRC))
Gs = sorted(int(g) for g in d["summary"])
out: dict[str, dict] = {"per_G": {}, "tests": {}}

for g in Gs:
    runs = [r for r in d["runs"] if int(r["group_size"]) == g]
    z = np.array([r["mean_zvf"] for r in runs], float)
    a = np.array([r["heldout_acc"] for r in runs], float)
    n = len(runs)
    tc = stats.t.ppf(0.975, n - 1)
    summ = d["summary"][str(g)]
    out["per_G"][g] = {
        "n_seeds": n,
        "seeds": sorted(int(r["seed"]) for r in runs),
        "n_prompts": sorted({r["n_prompts"] for r in runs}),
        "n_steps": sorted({r["n_steps"] for r in runs}),
        "zvf_mean": z.mean(),
        "zvf_sd": z.std(ddof=1),
        "zvf_ci95": [
            z.mean() - tc * z.std(ddof=1) / np.sqrt(n),
            z.mean() + tc * z.std(ddof=1) / np.sqrt(n),
        ],
        "zvf_summary_mean": summ.get("mean_zvf"),
        "acc_mean": a.mean(),
        "acc_sd": a.std(ddof=1),
        "acc_ci95": [
            a.mean() - tc * a.std(ddof=1) / np.sqrt(n),
            a.mean() + tc * a.std(ddof=1) / np.sqrt(n),
        ],
        "zvf_per_seed": z.tolist(),
        "acc_per_seed": a.tolist(),
    }

# ZVF trend in G: OLS of per-seed ZVF on log2 G (all runs), slope CI and p.
xs, ys = [], []
for r in d["runs"]:
    xs.append(np.log2(int(r["group_size"])))
    ys.append(r["mean_zvf"])
lr = stats.linregress(xs, ys)
tc = stats.t.ppf(0.975, len(xs) - 2)
out["tests"]["zvf_vs_log2G_ols"] = {
    "n_runs": len(xs),
    "slope_per_doubling": lr.slope,
    "slope_ci95": [lr.slope - tc * lr.stderr, lr.slope + tc * lr.stderr],
    "p_value": lr.pvalue,
    "r2": lr.rvalue**2,
}
rho = stats.spearmanr(xs, ys)
out["tests"]["zvf_vs_G_spearman"] = {"rho": rho.statistic, "p_value": rho.pvalue}

# Held-out accuracy across G: one-way ANOVA and Kruskal-Wallis on per-seed values.
groups = [out["per_G"][g]["acc_per_seed"] for g in Gs]
an = stats.f_oneway(*groups)
kw = stats.kruskal(*groups)
out["tests"]["acc_across_G"] = {
    "anova_F": an.statistic,
    "anova_p": an.pvalue,
    "kruskal_H": kw.statistic,
    "kruskal_p": kw.pvalue,
}
# Welch t-test G=2 vs G=16 held-out accuracy.
w = stats.ttest_ind(groups[0], groups[-1], equal_var=False)
out["tests"]["acc_G2_vs_G16_welch"] = {"t": w.statistic, "p_value": w.pvalue}

json.dump(out, open(DST, "w"), indent=1, default=float)
for g in Gs:
    p = out["per_G"][g]
    print(
        f"G={g:2d} n={p['n_seeds']} ZVF {p['zvf_mean']:.4f}±{p['zvf_sd']:.4f} "
        f"CI[{p['zvf_ci95'][0]:.4f},{p['zvf_ci95'][1]:.4f}] (summary {p['zvf_summary_mean']}) | "
        f"acc {p['acc_mean']:.4f}±{p['acc_sd']:.4f} CI[{p['acc_ci95'][0]:.4f},{p['acc_ci95'][1]:.4f}] "
        f"seeds={p['seeds']} prompts={p['n_prompts']} steps={p['n_steps']}"
    )
print(json.dumps(out["tests"], indent=1, default=float))
