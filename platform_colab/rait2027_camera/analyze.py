# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Pre-registered analysis for the two RAIT2027 camera-ready Colab jobs (see PREREGISTRATION.md).

  uv run analyze.py results/ [more paths ...] [--out results/analysis.json]

Each path is a unit JSON, a log holding 'RESULT {json}' lines, or a directory of either. The first
complete record per unit wins; later duplicates are counted and ignored.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

BOOT, BOOT_SEED = 10_000, 20261219
R1_BASELINE = "grpo"
PROTOCOL = {
    "rait2027_r1_matched_arms": lambda r: r["budget"] == 192 and r["heldout_n"] == 200,
    "rait2027_r44_group_grad": lambda r: r["steps"] == 40,
}


def records(paths):
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".json" and f.name != "analysis.json":
                yield json.loads(f.read_text())
            elif f.suffix in {".log", ".txt"}:
                for line in f.read_text().splitlines():
                    if line.startswith("RESULT "):
                        yield json.loads(line[7:])


def dedupe(recs, key):
    units, dupes = {}, 0
    for r in recs:
        k = key(r)
        if k in units:
            dupes += 1
        else:
            units[k] = r
    return units, dupes


def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    if len(d) <= 20:
        flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    else:
        flips = np.random.default_rng(BOOT_SEED).choice([1, -1], size=(100_000, len(d)))
    return float((np.abs((flips * d).mean(1)) >= obs - 1e-12).mean())


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        adj[k] = running
    return adj


def analyze_r1(units):
    arms = sorted({a for a, _ in units})
    per_arm = {}
    for arm in arms:
        rs = [units[k] for k in sorted(units) if k[0] == arm]
        gain = np.array([r["heldout_delta"] for r in rs])
        roll = np.array([r["total_rollouts"] for r in rs])
        per_arm[arm] = {
            "n_seeds": len(rs),
            "gain_mean": float(gain.mean()),
            "gain_sd": float(gain.std(ddof=1)) if len(rs) > 1 else None,
            "mean_zvf": float(np.mean([r["mean_zvf"] for r in rs])),
            "zvf_sampled": float(np.mean([r["zvf_sampled"] for r in rs])),
            "rollouts_mean": float(roll.mean()),
            "rollouts_min": int(roll.min()),
            "rollouts_max": int(roll.max()),
            "updates_mean": float(np.mean([r["actual_updates"] for r in rs])),
            "generated_tokens_mean": float(np.mean([r["generated_tokens"] for r in rs])),
            "gain_per_100_rollouts": float((gain / roll * 100).mean()),
            "heldout_pre_mean": float(np.mean([r["heldout_pre"] for r in rs])),
        }
    paired, pvals = {}, {}
    if R1_BASELINE in arms:
        base = {s: r["heldout_delta"] for (a, s), r in units.items() if a == R1_BASELINE}
        for arm in arms:
            if arm == R1_BASELINE:
                continue
            seeds = sorted(s for (a, s) in units if a == arm and s in base)
            d = np.array([units[(arm, s)]["heldout_delta"] - base[s] for s in seeds])
            if len(d) < 2:
                continue
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            pvals[arm] = sign_flip_p(d)
            paired[arm] = {
                "n": len(d),
                "mean_diff": float(d.mean()),
                "ci95": [float(d.mean() - half), float(d.mean() + half)],
                "sign_flip_p": pvals[arm],
            }
        for arm, p in holm(pvals).items():
            paired[arm]["holm_p"] = p
    return {"per_arm": per_arm, f"paired_vs_{R1_BASELINE}": paired}


def cluster_boot(clusters, stat):
    ids = np.unique(clusters)
    index = {c: np.flatnonzero(clusters == c) for c in ids}
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(BOOT):
        idx = np.concatenate([index[c] for c in rng.choice(ids, size=len(ids))])
        draws.append(stat(idx))
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def spearman(x, y):
    return float(stats.spearmanr(x, y).statistic)


def analyze_r44(units):
    g = [row for k in sorted(units) for row in units[k]["groups"]]
    s = [row for k in sorted(units) for row in units[k]["step_log"]]
    zero = np.array([row["zero_variance"] for row in g])
    norm_c = np.array([row["grad_norm_centred"] for row in g])
    norm_w = np.array([row["grad_norm_whitened"] for row in g])
    pcd = np.array([row["pcd"] for row in g])
    k = np.array([row["k"] for row in g])
    task = np.array([row["task"] for row in g])
    cluster = np.array([f"{row['seed']}:{row['step']}" for row in g])
    nz = ~zero
    xc, yc, cc = pcd[nz], norm_c[nz], cluster[nz]
    _, inv = np.unique(cc, return_inverse=True)
    yn = yc / (np.bincount(inv, weights=yc) / np.bincount(inv))[inv]
    kc = k[nz]

    def slope(idx):
        return float(np.polyfit(np.log(xc[idx]), np.log(yn[idx]), 1)[0])

    cfg = next(iter(units.values()))["config"]
    G = cfg["group_size"]
    scale = cfg["loss_divisor"] / G
    half = np.mean(yn[kc == G // 2] / xc[kc == G // 2])
    by_k = {}
    for kk in sorted(set(k.tolist())):
        m, mn = k == kk, kc == kk
        row = {
            "n": int(m.sum()),
            "pcd": float(pcd[m][0]),
            "mean_grad_norm_centred": float(norm_c[m].mean()),
        }
        if 0 < kk < G:
            row["mean_contrast_norm"] = float((norm_c[m] * scale / pcd[m]).mean())
            row["contrast_vs_k_half_within_step"] = float(np.mean(yn[mn] / xc[mn]) / half)
            row["contrast_vs_k_half_if_orthogonal_noise"] = float(
                np.sqrt((1 / kk + 1 / (G - kk)) / (4 / G))
            )
        by_k[str(kk)] = row
    by_task = {}
    for t in sorted(set(task.tolist())):
        m = (task == t) & nz
        by_task[t] = {
            "n_groups": int((task == t).sum()),
            "n_nonzero": int(m.sum()),
            "zvf": float(zero[task == t].mean()),
            "spearman_norm_pcd": spearman(pcd[m], norm_c[m]) if m.sum() > 2 else None,
        }

    seed_of_step = np.array([row["seed"] for row in s])
    sn = {
        f: np.array([row[f] for row in s])
        for f in ("grad_norm_centred_sum", "grad_norm_train_preclip", "gu", "mean_pcd")
    }

    def step_corr(a, b):
        return {
            "pearson": float(stats.pearsonr(sn[a], sn[b]).statistic),
            "ci95_seed_cluster": cluster_boot(
                seed_of_step, lambda i: stats.pearsonr(sn[a][i], sn[b][i]).statistic
            ),
        }

    return {
        "n_seeds": len(units),
        "n_groups": int(len(g)),
        "n_nonzero_groups": int(nz.sum()),
        "zero_variance_groups_exact_zero_grad": bool((norm_c[zero] == 0).all()),
        "primary_spearman_within_step_norm_vs_pcd": {
            "rho": spearman(xc, yn),
            "ci95_cluster_seed_step": cluster_boot(cc, lambda i: spearman(xc[i], yn[i])),
        },
        "loglog_slope_within_step_norm_on_pcd": {
            "slope": slope(np.arange(len(xc))),
            "ci95_cluster_seed_step": cluster_boot(cc, slope),
            "if_coherent_per_sample_gradients": 1.0,
            "if_orthogonal_noise": 0.5,
        },
        "spearman_pooled_raw_norm_vs_pcd": spearman(xc, yc),
        "spearman_norm_whitened_vs_pcd": spearman(xc, norm_w[nz]),
        "spearman_all_groups_incl_zero": spearman(pcd, norm_c),
        "by_k": by_k,
        "by_task": by_task,
        "step_level": {
            "centred_sum_vs_gu": step_corr("grad_norm_centred_sum", "gu"),
            "centred_sum_vs_mean_pcd": step_corr("grad_norm_centred_sum", "mean_pcd"),
            "train_preclip_vs_gu": step_corr("grad_norm_train_preclip", "gu"),
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="accept units that do not match the pre-registered protocol",
    )
    args = ap.parse_args()
    recs = [r for r in records(args.paths) if r.get("job") in PROTOCOL]
    off_protocol = sum(not PROTOCOL[r["job"]](r) for r in recs)
    if not args.smoke:
        recs = [r for r in recs if PROTOCOL[r["job"]](r)]
    r1, r1_dupes = dedupe(
        (r for r in recs if r.get("job") == "rait2027_r1_matched_arms"),
        lambda r: (r["arm"], r["seed"]),
    )
    r44, r44_dupes = dedupe(
        (r for r in recs if r.get("job") == "rait2027_r44_group_grad"), lambda r: r["seed"]
    )
    report = {
        "duplicates_ignored": {"r1": r1_dupes, "r44": r44_dupes},
        "off_protocol_units": {"count": off_protocol, "excluded": not args.smoke},
    }
    if r1:
        report["r1_matched_arms"] = analyze_r1(r1)
    if r44:
        report["r44_group_grad"] = analyze_r44(r44)
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


main()
