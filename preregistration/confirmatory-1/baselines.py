"""#1233, plan step 8: the pilot's logprob check against published tests, on the SAME
pairs (node view, reference) and the same split by prompt.

Honest pairs: a model's own top 20 on one backend against the same model's
log-probabilities on the other backend ({label}_cal_*_view20 + _lpref).
Substitutions: another quantization's top 20 under this reference
({label}_swapfrom_{set}_lpref + {other}_{set}_view20), as adjudicate.py builds them.

Per-answer tests, higher = more suspicious:
- pilot: truncated KL over the whole answer (adjudicate.answer_kl);
- logic_ks: LOGIC-style, two-sample Kolmogorov-Smirnov statistic between the node's
  top-20 logprobs and the reference's logprobs of the same tokens at 10 random
  positions; also uncalibrated, with LOGIC's published rule (flag when p < 0.95) and
  the conventional p < 0.05;
- first_token: LPT-style, only the first generated position (mean absolute gap of the
  top-20 logprobs), since Log Probability Tracking reads first-token logprobs.
Each calibrated test takes the pilot's rule: threshold = highest honest value of the
calibration half; groups of n: highest mean over draws of n calibration answers
(rule A), and since 4/12 also the group mean against the single-answer threshold (rule B).

Text-only MMD (Model Equality Testing, Gao et al.) is NOT run: it needs several
samples per prompt, and these sets hold one. Pairing one sample of each side on the
same prompts makes the permutation test almost never reject (0 % on every pair,
substitutions included, measured 2/12), so mmd_all() is kept but left out of main().

usage: python -I baselines.py <score_t07 dir> [out.json] [reference labels...]
"""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import os

from scipy.stats import beta, ks_2samp

D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
MIN_TOKENS = 8
# 5/12: EXTRA_HELD=1 adds the <label>_heldx_* sets to the held-out half only.
EXTRA_HELD = os.environ.get("EXTRA_HELD") == "1"
SEED = 1233
DRAWS = 1000
GROUPS = (1, 3, 5, 10)
KS_POSITIONS = 10
MMD_LEN = 50
MMD_PERMS = 200
MMD_GROUPS = (10, 25, 50)
MMD_TRIALS = 200


def rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def stats_for(view, ref, index):
    node = [[lp for _, lp in top] for top in view["top5"]]
    cand = ref["cand_lp"]
    per = [sum(math.exp(a) * (a - b) for a, b in zip(n, r)) for n, r in zip(node, cand)]
    rng = random.Random(SEED * 100003 + index)
    pos = sorted(rng.sample(range(len(node)), min(KS_POSITIONS, len(node))))
    x = [a for t in pos for a in node[t]]
    y = [b for t in pos for b in cand[t][: len(node[t])]]
    ks = ks_2samp(x, y)
    first = sum(abs(a - b) for a, b in zip(node[0], cand[0])) / len(node[0])
    return {"pilot": sum(per) / len(per), "logic_ks": float(ks.statistic),
            "logic_p": float(ks.pvalue), "first_token": first}


def honest_answers(label, kind="cal"):
    """Honest answers of the `<label>_<kind>_*` sets. `cal` sets are split by prompt;
    `heldx` sets (5/12, prompts the split never saw) only join the held-out half."""
    out = []
    for view in sorted(D.glob(f"{label}_{kind}_*_view20.jsonl")):
        lpref = view.with_name(view.name.replace("_view20.jsonl", "_lpref.jsonl"))
        gen = view.with_name(view.name.replace("_view20.jsonl", "_gen.jsonl"))
        if not (lpref.exists() and gen.exists()):
            continue
        for i, (g, v, r) in enumerate(zip(rows(gen), rows(view), rows(lpref))):
            if len(v["top5"]) >= MIN_TOKENS:
                out.append({"prompt": tuple(g["prompt_tokens"]), **stats_for(v, r, i)})
    return out


def swap_sets(label):
    for swap in sorted(D.glob(f"{label}_swapfrom_*_lpref.jsonl")):
        set_name = swap.name[len(f"{label}_swapfrom_"):-len("_lpref.jsonl")]
        other = [p for p in D.glob(f"*_{set_name}_view20.jsonl") if not p.name.startswith(label + "_")]
        if not other:
            continue
        served = other[0].name[: -len(f"_{set_name}_view20.jsonl")]
        answers = [stats_for(v, r, i) for i, (v, r) in enumerate(zip(rows(other[0]), rows(swap)))
                   if len(v["top5"]) >= MIN_TOKENS]
        yield served, set_name, answers


def upper95(k, n):
    """Two-sided 95% Clopper-Pearson upper bound on a rate seen k times in n."""
    return 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))


def auc(neg, pos):
    """P(substitute scores above honest), ties counted half."""
    neg = np.asarray(neg)
    pos = np.asarray(pos)
    order = np.sort(neg)
    below = np.searchsorted(order, pos, side="left")
    equal = np.searchsorted(order, pos, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(neg) * len(pos)))


def evaluate(label):
    honest = honest_answers(label)
    if not honest:
        return None
    prompts = sorted({a["prompt"] for a in honest})
    random.Random(SEED).shuffle(prompts)
    half = set(prompts[: len(prompts) // 2])
    cal = [a for a in honest if a["prompt"] in half]
    held = [a for a in honest if a["prompt"] not in half]
    result = {"honest": len(honest), "calibration": len(cal), "held_out": len(held), "tests": {}}
    if EXTRA_HELD:
        extra = [a for a in honest_answers(label, "heldx") if a["prompt"] not in set(prompts)]
        held += extra
        result["held_out_extra"] = len(extra)
        result["held_out"] = len(held)
    swaps = list(swap_sets(label))
    for test in ("pilot", "logic_ks", "first_token"):
        rng = random.Random(SEED)
        cal_vals = [a[test] for a in cal]
        thresholds = {n: max(sum(rng.sample(cal_vals, n)) / n for _ in range(DRAWS))
                      for n in GROUPS if n <= len(cal_vals)}
        held_alarms = sum(a[test] > thresholds[1] for a in held)
        entry = {"threshold": thresholds[1],
                 "held_out_false_alarms": held_alarms,
                 "held_out_false_alarm_upper95": upper95(held_alarms, len(held)),
                 "group_held_out_false_alarms": {}, "group_held_out_false_alarms_ruleB": {}, "swaps": {}}
        held_vals = [a[test] for a in held]
        for n in GROUPS[1:]:
            if n in thresholds and len(held_vals) >= n:
                draws = [sum(rng.sample(held_vals, n)) / n for _ in range(DRAWS)]
                entry["group_held_out_false_alarms"][n] = sum(d > thresholds[n] for d in draws) / DRAWS
                # Rule B (4/12): the group mean against the single-answer threshold.
                entry["group_held_out_false_alarms_ruleB"][n] = sum(d > thresholds[1] for d in draws) / DRAWS
        for served, set_name, answers in swaps:
            vals = [a[test] for a in answers]
            sw = {"answers": len(vals), "caught_single": sum(v > thresholds[1] for v in vals) / len(vals),
                  "auc_vs_honest": auc([a[test] for a in honest], vals)}
            for n in GROUPS[1:]:
                if n in thresholds and len(vals) >= n:
                    draws = [sum(rng.sample(vals, n)) / n for _ in range(DRAWS)]
                    sw[f"caught_groups_of_{n}"] = sum(d > thresholds[n] for d in draws) / DRAWS
                    sw[f"caught_groups_of_{n}_ruleB"] = sum(d > thresholds[1] for d in draws) / DRAWS
            entry["swaps"][f"{served} served as {label} ({set_name})"] = sw
        result["tests"][test] = entry
    # LOGIC without calibration. Its blog (5 Nov 2025) accepts a node only when the KS
    # p-value is at least 0.95 (p_min = 0.95): flagged when p < 0.95. The conventional
    # reading p < 0.05 is kept for comparison with earlier runs.
    for name, alpha in (("logic_ks_p095_published", 0.95), ("logic_ks_p005_uncalibrated", 0.05)):
        fixed = {"held_out_false_alarms": sum(a["logic_p"] < alpha for a in held),
                 "all_honest_false_alarm_rate": sum(a["logic_p"] < alpha for a in honest) / len(honest), "swaps": {}}
        for served, set_name, answers in swaps:
            fixed["swaps"][f"{served} served as {label} ({set_name})"] = sum(a["logic_p"] < alpha for a in answers) / len(answers)
        result["tests"][name] = fixed
    return result


def texts(path):
    return {tuple(r["prompt_tokens"]): r["response_tokens"][:MMD_LEN] for r in rows(path)}


def padded(seqs):
    """Token ids padded to MMD_LEN with -1 - row, so padding never matches."""
    out = np.empty((len(seqs), MMD_LEN), dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i] = -1 - i
        out[i, : len(s)] = s
    return out


def hamming_gram(xs, ys):
    """Kernel: share of the first MMD_LEN positions where both sequences agree."""
    return (padded(xs)[:, None, :] == padded(ys)[None, :, :]).sum(-1) / MMD_LEN


def mmd_p(xs, ys, rng):
    """Permutation p-value of the unbiased MMD^2 between two equal-size samples."""
    z = xs + ys
    gram = hamming_gram(z, z)
    m = len(xs)

    def stat(idx):
        a, b = idx[:m], idx[m:]
        kxx = gram[np.ix_(a, a)]
        kyy = gram[np.ix_(b, b)]
        kxy = gram[np.ix_(a, b)]
        return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                - 2 * kxy.mean())

    base = np.arange(2 * m)
    observed = stat(base)
    count = sum(stat(rng.permutation(2 * m)) >= observed for _ in range(MMD_PERMS))
    return (count + 1) / (MMD_PERMS + 1)


def mmd_power(ref_path, cand_path, rng):
    ref, cand = texts(ref_path), texts(cand_path)
    common = sorted(set(ref) & set(cand))
    out = {"prompts": len(common)}
    for n in MMD_GROUPS:
        if n > len(common):
            continue
        hits = 0
        for _ in range(MMD_TRIALS):
            pick = rng.sample(common, n)
            hits += mmd_p([ref[p] for p in pick], [cand[p] for p in pick], np.random.default_rng(rng.randrange(1 << 30))) < 0.05
        out[f"rejected_groups_of_{n}"] = hits / MMD_TRIALS
    return out


def mmd_all():
    out = {}
    rng = random.Random(SEED)
    pairs = [("q25_05b_q8", "q25_05b_q4", "t07cpu194", "t07cuda194"),
             ("q25_05b_q4", "q25_05b_q8", "t07cpu194", "t07cuda194"),
             ("q38_27b", "q38_27bks", "t07cpu48", "t07cuda146")]
    for claimed, served, ref_set, node_set in pairs:
        ref = D / f"{claimed}_cal_{ref_set}_gen.jsonl"
        honest = D / f"{claimed}_cal_{node_set}_gen.jsonl"
        swap = D / f"{served}_cal_{node_set}_gen.jsonl"
        if not (ref.exists() and honest.exists() and swap.exists()):
            continue
        out[f"{claimed} on {ref_set} vs {claimed} on {node_set} (honest)"] = mmd_power(ref, honest, rng)
        out[f"{claimed} on {ref_set} vs {served} on {node_set} (substitute)"] = mmd_power(ref, swap, rng)
    return out


def main():
    report = {}
    for label in sys.argv[3:] or ("q25_05b_q8", "q25_05b_q4", "q38_27b"):
        r = evaluate(label)
        if r:
            report[label] = r
    text = json.dumps(report, indent=1)
    print(text)
    if OUT:
        OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
