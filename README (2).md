# ISR sufficiency verification on code, from 0.5B to 7B

[ntkmirror](https://github.com/leochlon/ntkmirror)'s ISR verifier scores whether a claim is *fully supported* by a set of evidence spans: it verbalizes the spans and claim, scores the choice sequences `" YES"` and `" NO"` by teacher forcing, and reads q = P(YES). Its calibration and the underlying dispersion law ([arXiv:2509.11208](https://arxiv.org/abs/2509.11208), Chlon et al.) have been characterised on QA-style natural-language evidence. I tested whether the sufficiency signal transfers to **code**: the claim is a function's docstring, the evidence is the function's body with its own docstring stripped out, and the verifier has to decide whether the code supports the description. Same protocol, four model sizes — Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B.

Headline: it transfers, and it scales cleanly. A token-overlap baseline already reaches AUROC ~0.68–0.80; the 0.5B verifier is *worse* than that baseline; the signal crosses it at 1.5B and reaches 0.90 on the hardest negatives at 7B, confidence intervals disjoint. There is also a stranger second observation — where the groundedness signal physically *lives* changes with scale — which I've put in an open-questions section rather than the headline, because it is real but I can't fully pin it down.

## Setup

**Task and scoring.** Each item is a claim plus up to 5 evidence spans, scored by the deployed ISR verifier from [ntkmirror](https://github.com/leochlon/ntkmirror) — the verifier as shipped, not a reimplementation. I report `q_canon` (the canonical span ordering) as the primary score; `q_marg` (averaged over 6 evidence orderings) is statistically equivalent throughout, within ~0.005 AUROC at every scale.

**Dataset.** Built from CodeSearchNet (Python split, via the parquet mirror `claudios/code_search_net` so it loads on current `datasets` without the deprecated loading scripts). For each sampled function, the claim is the first sentence of its docstring and the grounded evidence is the function body. Functions are filtered to ≥3 lines, a real docstring, and non-test. Critically, **each function's own docstring is removed from its evidence** (via `ast`, with a regex fallback) so the claim text cannot leak into the code that supposedly supports it — without this, the task collapses into trivial string-matching. Bodies are chunked into ≤5 spans of ≤240 chars to match ntkmirror's ISR loader regime.

**Distractor tiers.** Each grounded claim is paired with insufficient evidence at three hardness tiers: **T1** a random function from a *different* repo; **T2** a different function from the *same* repo; **T3** the nearest function by BM25 over code tokens — a same-topic hard negative. Reporting AUROC per tier separates easy topic mismatches (T1/T2) from the genuinely hard case (T3).

**Full benchmark vs. scored subset.** The released benchmark `code_isr.jsonl` has 400 grounded claims and 1,564 rows (gold 400, T1 400, T2 364, T3 400; 36 claims came from single-function repos with no same-repo distractor). The scale study scored a fixed 200-claim subset (`code_isr_sweep.jsonl`, 783 rows: 200 grounded, 583 distractors — T1 200, T2 183, T3 200) *identically* across all four models, so the cross-scale numbers are apples-to-apples.

**Dispersion metric** (for the open-question section only). Standard deviation of the per-ordering score on the **logit scale** — storing probabilities saturates near 0 and destroys the estimate, the lesson carried over from the [dispersion-law study](https://github.com/Hc1012/order-dispersion-scaling). Only multi-span rows (596 / 783) have a defined dispersion.

**Models and hardware.** Qwen2.5-Instruct 0.5B / 1.5B / 3B / 7B in fp16. Everything ran on a free Colab T4 plus a short L4 session; the full four-model sweep is ~16 minutes on an L4.

## Result: sufficiency verification transfers to code and sharpens with scale

Per-tier AUROC (`q_canon`, grounded vs. that tier), with bootstrap 95% CIs over the 200-claim subset:

| model | T1 (random fn) | T2 (same-repo fn) | T3 (BM25 hard neg) |
|---|---|---|---|
| **lexical baseline** | 0.80 [0.76, 0.84] | 0.78 [0.73, 0.82] | 0.68 [0.63, 0.73] |
| 0.5B | 0.63 [0.57, 0.68] | 0.63 [0.58, 0.69] | 0.54 [0.48, 0.60] |
| 1.5B | 0.96 [0.94, 0.97] | 0.94 [0.91, 0.95] | 0.85 [0.81, 0.89] |
| 3B | 0.97 [0.96, 0.99] | 0.96 [0.94, 0.98] | 0.89 [0.85, 0.92] |
| 7B | 0.98 [0.97, 0.99] | 0.97 [0.96, 0.99] | 0.90 [0.87, 0.93] |

Three things stand out.

**The verifier's value over a lexical heuristic is entirely a scale phenomenon.** Plain token overlap between claim and code already reaches 0.68–0.80; the 0.5B verifier sits *below* it on every tier (0.54 on T3 — worse than keyword-matching). The LLM signal overtakes the baseline at 1.5B and by 7B clears it decisively: on the hardest tier, 0.90 [0.87, 0.93] vs the baseline's 0.68 [0.63, 0.73], confidence intervals disjoint. The result isn't "an LLM verifier works on code" — it's that the verifier *earns its keep* over a lexical baseline only above ~1.5B.

**The difficulty ordering is clean and stable.** T1 > T2 > T3 at every scale: random functions are trivial, same-repo functions a little harder, and the BM25 same-topic negatives are the genuinely hard case. T3 is where the headroom is, and where the verifier is doing semantic work rather than topic-matching.

**Overall (grounded vs. all distractors), the score scales monotonically:** `q_canon` 0.60 → 0.91 → 0.94 → 0.95 across 0.5B / 1.5B / 3B / 7B (`q_marg` within 0.005 at every point).

![ISR sufficiency AUROC vs model size on code](code_isr_scale_curve.png)

## Open question: where the groundedness signal lives migrates with scale

This is the part I can't fully close, so I'm flagging it rather than claiming it. Measuring per-claim order-dispersion (logit scale) against the gold label, the correlation is *not* stable across scale — it spikes at 3B:

| model | corr(dispersion, supported) | 95% CI |
|---|---|---|
| 0.5B | −0.11 | [−0.17, −0.04] |
| 1.5B | +0.05 | [−0.04, +0.13] (n.s.) |
| 3B | **+0.60** | [+0.54, +0.66] |
| 7B | +0.15 | [+0.08, +0.23] |

The 3B value is robust — it reproduces at a second random-ordering seed (+0.58 [0.51, 0.64]) — but it is **not** the monotonic-with-scale pattern that QA evidence shows in the [dispersion-law study](https://github.com/Hc1012/order-dispersion-scaling). On code it peaks at mid-scale and fades.

Looking at where the verifier's probabilities actually sit explains the spike:

| model | median q (grounded) | median q (distractor) | % grounded pinned <0.01 | mean logit-dispersion, grounded vs. distractor |
|---|---|---|---|---|
| 0.5B | 0.45 | 0.38 | 0% | 0.28 vs 0.34 |
| 1.5B | 0.07 | 0.004 | 6% | 0.34 vs 0.32 |
| 3B | 0.000 | 0.000 | 98% | 0.82 vs 0.11 |
| 7B | 0.03 | 0.000 | 32% | 0.65 vs 0.47 |

At 3B the underlying model assigns P(supported) ≈ 0 to almost everything under the canonical ordering — 98% of *grounded* claims are pinned below 0.01. Point-wise it looks hopeless. But the grounded claims are *fragile* rejections: some evidence orderings flip them off the floor, producing large logit-scale spread (0.82), while distractors are *stable* rejections that no ordering rescues (0.11). The signal the point estimate has hollowed out survives in the order-sensitivity — and notably the ranking holds up regardless (`q_canon` AUROC is still 0.94 at 3B). As model size grows, grounded claims lift off the floor in level again (7B) and the dispersion gap narrows.

Two honest qualifications. First, **dispersion is not a usable feature here:** folding logit-dispersion into the score gives zero AUROC lift over `q_marg` at every scale — `q_marg` already averages over the orderings, so it already absorbs the fragility. The dispersion correlation is diagnostic of the 3B regime, not an extra signal to exploit. Second, this is **one model per scale** (the Qwen2.5 series), and the 98%-pinned behaviour at 3B is non-monotonic (6% → 98% → 32%), so it may be a calibration quirk of that specific 3B-Instruct checkpoint on the YES/NO prompt rather than a scale law. Telling those apart needs a second model family.

## Caveats

One dataset construction (CodeSearchNet, Python), one model family (Qwen2.5-Instruct), 200 claims in the scored subset, six evidence orderings, spans capped at 5×240 chars — so long functions are truncated and code evidence is much shorter than the QA study's 8–48 spans, which is itself a candidate explanation for the different dispersion behaviour. Only the 3B run was repeated at a second seed. Claims are raw docstring first-sentences with no templating, so register varies across items. The lexical baseline is simple token overlap; a stronger retrieval baseline would be a tougher bar to clear. Within the study, all four models share one pipeline, so the scale trend itself does not depend on these choices.

## Files and reproduction

- `code_isr.jsonl` — the full benchmark, 400 grounded claims / 1,564 rows (`claim`, `spans`, `supported`, `id`).
- `code_isr_sidecar.jsonl` — per-row tier and provenance (`id` → tier, repo, function, path).
- `code_isr_sweep.jsonl` — the fixed 200-claim subset scored across all four models.
- `sweep_out_{0.5B,1.5B,3B,7B}.json` — raw per-model output, including every per-ordering score, so all numbers recompute from the files.
- `sweep_out_3B_seed1.json` — the 3B seed replication.
- `build_dataset.py` — CodeSearchNet → evidence-ablation builder (docstring stripping, BM25 distractor tiers).
- `analyze.py` — recomputes every table above and regenerates the figure from the JSONLs (no GPU).
- `code_isr_scale_curve.png` — the figure.

Built on the ISR verifier from [ntkmirror](https://github.com/leochlon/ntkmirror) (Chlon, Hassana Labs). Extends my [ISR calibration study](https://github.com/Hc1012/ntkmirror-isr-calibration) and [dispersion-law scale study](https://github.com/Hc1012/order-dispersion-scaling). Dataset construction is seeded and deterministic; every reported number recomputes from the committed JSONLs via `analyze.py`.
