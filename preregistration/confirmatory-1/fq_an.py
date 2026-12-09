"""Quantized forger on Llama 3.1 8B (#1233 point 4): a cheap quant decodes, the claimed
Q8_0 supplies the top 20 by a prefill pass, the Q8_0 reference on CPU judges.

For the honest Q8_0 set and each forger, per answer: the pilot's truncated KL (view20 +
lpref), the teacher-forced agreement with the reference's first choice, and the drift
(mean of log p_ref(token) + H_ref) from the reference's text score. Then the pilot's rules
on the seed-1233 split by prompt: share of forged answers past the honest calibration
extreme, one at a time; drift is calibrated over many splits by fg_cal.py.
usage: python -I fq_an.py <score_l31 dir> [out.json]
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
HONEST = "l31_q8_cal_t07cuda100"
FORGERS = ("l31_q8_forgeq4m_t07", "l31_q8_forgeq4s_t07")
MIN_KL, MIN_DRIFT = 8, 32


def rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def answers(label):
    gen, view, lpref, score = (rows(D / f"{label}_{k}.jsonl") for k in ("gen", "view20", "lpref", "score"))
    out = []
    for g, v, r, s in zip(gen, view, lpref, score):
        a = {"prompt": tuple(g["prompt_tokens"]), "kl": None, "agree": None, "drift": None}
        node = [[lp for _, lp in top] for top in v["top5"]]
        if len(node) >= MIN_KL:
            per = [sum(math.exp(x) * (x - y) for x, y in zip(n, c)) for n, c in zip(node, r["cand_lp"])]
            a["kl"] = sum(per) / len(per)
        m = s.get("match") or []
        if m:
            a["agree"] = sum(m) / len(m)
        if len(s.get("lpt") or []) >= MIN_DRIFT:
            a["drift"] = statistics.mean(x + h for x, h in zip(s["lpt"], s["H"]))
        out.append(a)
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 5) if xs else None


honest = answers(HONEST)
prompts = sorted({a["prompt"] for a in honest})
random.Random(1233).shuffle(prompts)
cal_set = set(prompts[: len(prompts) // 2])
cal = [a for a in honest if a["prompt"] in cal_set]
held = [a for a in honest if a["prompt"] not in cal_set]
rules = {"kl": (max, lambda x, t: x > t), "agree": (min, lambda x, t: x < t), "drift": (min, lambda x, t: x < t)}
report = {"honest_answers": len(honest), "calibration": len(cal), "held_out": len(held), "checks": {}}
for key, (extreme, flags) in rules.items():
    vals = [a[key] for a in cal if a[key] is not None]
    t = extreme(vals)
    held_vals = [a[key] for a in held if a[key] is not None]
    entry = {"threshold": round(t, 6), "honest_median": med(a[key] for a in honest),
             "held_out_false_alarms": f"{sum(flags(x, t) for x in held_vals)}/{len(held_vals)}"}
    for f in FORGERS:
        fv = [a[key] for a in answers(f) if a[key] is not None]
        entry[f] = {"median": med(fv), "flagged": f"{sum(flags(x, t) for x in fv)}/{len(fv)}"}
    report["checks"][key] = entry
print(json.dumps(report, indent=1))
if OUT:
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
