#!/usr/bin/env python3
"""
analyze.py - recompute every table in the README and regenerate the figure
from the committed JSONL/JSON files alone. No GPU, no model loading.

    python analyze.py

Expects, in the working directory:
    code_isr_sweep.jsonl, code_isr_sidecar.jsonl,
    sweep_out_0.5B.json, sweep_out_1.5B.json, sweep_out_3B.json, sweep_out_7B.json
(file names with underscores - sweep_out_0_5B.json - are also accepted.)
"""
import json, glob, re, os
import numpy as np

rng = np.random.default_rng(0)
ORDER = ["0.5B", "1.5B", "3B", "7B"]

def auroc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    p = int((y == 1).sum()); n = int((y == 0).sum())
    if p == 0 or n == 0: return float("nan")
    o = np.argsort(s, kind="mergesort"); rk = np.empty(len(s), float)
    rk[o] = np.arange(1, len(s) + 1); ss = s[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        if j > i: rk[o[i:j + 1]] = (rk[o[i]] + rk[o[j]]) / 2
        i = j + 1
    return (rk[y == 1].sum() - p * (p + 1) / 2) / (p * n)

def boot_ci(scores, labels, n_boot=2000):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    idx = np.arange(len(s)); out = []
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        a = auroc(s[b], y[b])
        if a == a: out.append(a)
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (float("nan"), float("nan"))

def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6); return np.log(q / (1 - q))

def toks(s):
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(s).lower())

def load():
    side = {s["id"]: s for s in (json.loads(l) for l in open("code_isr_sidecar.jsonl"))}
    data = {}
    for l in open("code_isr_sweep.jsonl"):
        r = json.loads(l); data[r["id"]] = r
    models = {}
    for f in sorted(glob.glob("sweep_out_*.json")):
        raw = os.path.basename(f)[len("sweep_out_"):-len(".json")]
        if "seed" in raw: continue
        tag = raw.replace("0_5", "0.5").replace("1_5", "1.5")
        models[tag] = {r["id"]: r for r in json.load(open(f))["rows"]}
    tags = [t for t in ORDER if t in models]
    return side, data, models, tags

def per_tier(side, data, models, tags):
    """AUROC + 95% CI for gold-vs-tier, for the lexical baseline and each model."""
    ids = [i for i in data if i in side]
    gold = [i for i in ids if side[i]["tier"] == "gold"]
    def lex(i):
        ct = set(toks(data[i]["claim"])); et = set(toks(" ".join(data[i]["spans"])))
        return len(ct & et) / len(ct) if ct else 0.0
    scorers = {"lexical": lex}
    for t in tags: scorers[t] = (lambda i, t=t: models[t][i]["q_canon"])
    res = {}
    for label, sc in scorers.items():
        res[label] = {}
        for tier in ["T1", "T2", "T3"]:
            neg = [i for i in ids if side[i]["tier"] == tier]
            g = gold + neg; y = [1] * len(gold) + [0] * len(neg)
            vals = [sc(i) for i in g]
            res[label][tier] = (auroc(vals, y), *boot_ci(np.array(vals), np.array(y)))
    return res, ids, gold

def main():
    side, data, models, tags = load()
    res, ids, gold = per_tier(side, data, models, tags)
    neg_all = [i for i in ids if side[i]["tier"] != "gold"]
    print(f"models: {tags} | grounded={len(gold)} distractors={len(neg_all)}\n")

    print("=== per-tier AUROC (q_canon; token-overlap for lexical) + bootstrap 95% CI ===")
    print(f"{'':9}" + "".join(f"{t:>23}" for t in ["T1", "T2", "T3"]))
    for label in ["lexical"] + tags:
        line = f"{label:9}"
        for tier in ["T1", "T2", "T3"]:
            a, lo, hi = res[label][tier]
            line += f"{a:.3f} [{lo:.2f},{hi:.2f}]".rjust(23)
        print(line)

    print("\n=== overall AUROC by scale (grounded vs all distractors) ===")
    y = [1] * len(gold) + [0] * len(neg_all); g = gold + neg_all
    print(f"{'model':8}{'q_canon':>10}{'q_marg':>10}")
    for t in tags:
        qc = auroc([models[t][i]["q_canon"] for i in g], y)
        qm = auroc([models[t][i]["q_marg"] for i in g], y)
        print(f"{t:8}{qc:>10.3f}{qm:>10.3f}")

    print("\n=== corr(log-odds dispersion, supported), multi-span rows + bootstrap 95% CI ===")
    print(f"{'model':8}{'corr':>9}{'95% CI':>18}{'n':>7}")
    for t in tags:
        mo = models[t]; ms = [i for i in ids if mo[i]["n_spans"] >= 2 and "ordering_scores" in mo[i]]
        ys = np.array([1 if side[i]["tier"] == "gold" else 0 for i in ms], float)
        d = np.array([logit(np.array(mo[i]["ordering_scores"])).std() for i in ms])
        if d.std() == 0: continue
        r = np.corrcoef(d, ys)[0, 1]; idx = np.arange(len(ms)); bs = []
        for _ in range(2000):
            b = rng.choice(idx, len(idx), replace=True)
            if d[b].std() == 0 or ys[b].std() == 0: continue
            bs.append(np.corrcoef(d[b], ys[b])[0, 1])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{t:8}{r:>+9.3f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{len(ms):>7}")

    print("\n=== regime: probability level + log-odds dispersion by class ===")
    print(f"{'model':8}{'med q gold':>12}{'med q neg':>12}{'%gold<.01':>11}{'disp gold':>11}{'disp neg':>10}")
    for t in tags:
        rows = list(models[t].values())
        gd = [r for r in rows if r["supported"] == 1]; ng = [r for r in rows if r["supported"] == 0]
        dg = np.mean([logit(np.array(r["ordering_scores"])).std() for r in gd if r["n_spans"] >= 2])
        dn = np.mean([logit(np.array(r["ordering_scores"])).std() for r in ng if r["n_spans"] >= 2])
        pinned = 100 * np.mean([r["q_marg"] < 0.01 for r in gd])
        print(f"{t:8}{np.median([r['q_marg'] for r in gd]):>12.4f}"
              f"{np.median([r['q_marg'] for r in ng]):>12.4f}{pinned:>10.0f}%{dg:>11.3f}{dn:>10.3f}")

    make_figure(res, tags)
    print("\nwrote code_isr_scale_curve.png")

def make_figure(res, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter
    xmap = {"0.5B": 0.5, "1.5B": 1.5, "3B": 3.0, "7B": 7.0}
    x = np.array([xmap[t] for t in tags])
    colors = {"T1": "#9ecae1", "T2": "#3182bd", "T3": "#c0392b"}
    names = {"T1": "T1  random function (easy)", "T2": "T2  same-repo function (medium)",
             "T3": "T3  BM25 hard negative (hard)"}
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    lexT3 = res["lexical"]["T3"][0]; lexT1 = res["lexical"]["T1"][0]
    ax.axhspan(lexT3, lexT1, color="0.6", alpha=0.13, zorder=0)
    ax.axhline(lexT3, ls=(0, (5, 4)), lw=1.3, color="0.45", zorder=1)
    ax.text(max(x) * 1.04, lexT3 - 0.004, f"token-overlap baseline\n(hard-negative T3 = {lexT3:.2f})",
            fontsize=8.5, color="0.35", ha="right", va="top")
    for tier in ["T1", "T2", "T3"]:
        ys = np.array([res[t][tier][0] for t in tags])
        lo = np.array([res[t][tier][1] for t in tags]); hi = np.array([res[t][tier][2] for t in tags])
        ax.errorbar(x, ys, yerr=np.vstack([ys - lo, hi - ys]), marker="o", ms=6, lw=2,
                    capsize=3, color=colors[tier], label=names[tier], zorder=3)
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_major_formatter(FixedFormatter([t.replace("B", ".0B") if t in ("3B", "7B") else t for t in tags]))
    ax.set_xlim(min(x) * 0.84, max(x) * 1.2); ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("model parameters", fontsize=11)
    ax.set_ylabel("sufficiency AUROC  (grounded vs. distractor)", fontsize=11)
    ax.set_title("ISR sufficiency verification transfers to code and scales with model size\n"
                 "CodeSearchNet (Python), Qwen2.5, 200 claims, 95% CI, q_canon", fontsize=11.5, loc="left")
    ax.grid(True, which="major", ls=":", lw=0.6, color="0.8")
    ax.legend(title="negative tier", fontsize=9, title_fontsize=9, loc="lower right", framealpha=0.95)
    plt.tight_layout(); plt.savefig("code_isr_scale_curve.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    main()
